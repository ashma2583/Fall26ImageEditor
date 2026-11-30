import argparse
import os
import random
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from diffusers import (
    AutoencoderKL,
    EulerAncestralDiscreteScheduler,
    StableDiffusionInpaintPipeline,
    UNet2DConditionModel,
)
from PIL import Image, ImageFilter, ImageOps
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm.auto import tqdm
from transformers import (
    CLIPSegForImageSegmentation,
    CLIPSegProcessor,
    CLIPTextModel,
    CLIPTokenizer,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.baseline import InstructPix2PixModel  # noqa: E402

BASE = "timbrooks/instruct-pix2pix"
CLIPSEG = "CIDAS/clipseg-rd64-refined"
INPAINT = "stable-diffusion-v1-5/stable-diffusion-inpainting"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_magicbrush_masked(resolution=256, streaming=False, name="osunlp/MagicBrush"):
    dataset = load_dataset(
        name,
        data_files={"train": "data/train-*", "test": "data/test-*"},
        streaming=streaming,
        token=os.getenv("HF_TOKEN"),
        verification_mode="no_checks",
    )

    image_tf = transforms.Compose([
        transforms.Resize((resolution, resolution)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    mask_tf = transforms.Compose([
        transforms.Resize((resolution, resolution), interpolation=InterpolationMode.NEAREST),
        transforms.ToTensor(),
    ])

    def preprocess(batch):
        return {
            "source": [image_tf(img.convert("RGB")) for img in batch["source_img"]],
            "target": [image_tf(img.convert("RGB")) for img in batch["target_img"]],
            "mask": [(mask_tf(m.convert("L")) > 0.5).float() for m in batch["mask_img"]],
            "instruction": batch["instruction"],
        }

    for split in dataset:
        if streaming:
            dataset[split] = dataset[split].map(preprocess, batched=True, batch_size=16)
        else:
            dataset[split].set_transform(preprocess)

    return dataset["train"], dataset["test"]


def collate_batch(rows):
    return {
        "source": torch.stack([torch.as_tensor(r["source"]) for r in rows]),
        "target": torch.stack([torch.as_tensor(r["target"]) for r in rows]),
        "mask": torch.stack([torch.as_tensor(r["mask"]) for r in rows]),
        "instruction": [r["instruction"] for r in rows],
    }


class MaskedInstructPix2PixModel(InstructPix2PixModel):
    def __init__(self, model_id, device, source_drop_rate, instruction_drop_rate, mask_drop_rate=0.1):
        super().__init__(model_id, device, source_drop_rate, instruction_drop_rate)
        self.mask_drop_rate = mask_drop_rate

        old = self.unet.conv_in
        if old.in_channels == 8:
            new = nn.Conv2d(
                9, old.out_channels,
                kernel_size=old.kernel_size,
                stride=old.stride,
                padding=old.padding,
            ).to(device=old.weight.device, dtype=old.weight.dtype)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :8].copy_(old.weight)
                if old.bias is not None:
                    new.bias.copy_(old.bias)
            self.unet.conv_in = new
            self.unet.register_to_config(in_channels=9)
        elif old.in_channels != 9:
            raise ValueError(f"Expected an 8- or 9-channel UNet, got {old.in_channels}")

    def forward(self, source, target, instructions, mask):
        with torch.no_grad():
            scale = self.vae.config.scaling_factor
            source_latents = self.vae.encode(source).latent_dist.sample() * scale
            target_latents = self.vae.encode(target).latent_dist.sample() * scale
            if self.training and self.source_drop_rate:
                drop = torch.rand(source.shape[0], device=source.device) < self.source_drop_rate
                source_latents = source_latents.masked_fill(drop[:, None, None, None], 0)
            if self.training and self.instruction_drop_rate:
                instructions = [
                    "" if torch.rand(()).item() < self.instruction_drop_rate else text
                    for text in instructions
                ]
            ids = self.tokenizer(
                instructions,
                padding="max_length",
                truncation=True,
                max_length=self.tokenizer.model_max_length,
                return_tensors="pt",
            ).input_ids.to(self.device)
            text_encodings = self.text_encoder(ids)[0]

            m = F.interpolate(mask.to(self.device).float(), size=target_latents.shape[-2:], mode="nearest")
            if self.training and self.mask_drop_rate:
                drop_m = torch.rand(m.shape[0], device=m.device) < self.mask_drop_rate
                m = torch.where(drop_m[:, None, None, None], torch.ones_like(m), m)

        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (target_latents.shape[0],), device=self.device,
        ).long()
        noise = torch.randn_like(target_latents)
        noisy = self.noise_scheduler.add_noise(target_latents, noise, timesteps)
        model_input = torch.cat([noisy, source_latents, m.to(noisy.dtype)], dim=1)
        pred = self.unet(model_input, timesteps, encoder_hidden_states=text_encodings).sample
        if self.noise_scheduler.config.prediction_type == "v_prediction":
            expected = self.noise_scheduler.get_velocity(target_latents, noise, timesteps)
        else:
            expected = noise
        return F.mse_loss(pred.float(), expected.float())


def train(args):
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    s = config["training"]
    ms = config["model"]
    ds = config["dataset"]

    seed = int(s["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(args.device or ms["device"])
    precision = s.get("mixed_precision", "no")
    if precision is False:
        precision = "no"
    if device.type != "cuda" and precision == "fp16":
        precision = "no"

    accumulation = int(s["gradient_accumulation_steps"])
    batch_size = args.batch_size or int(s["batch_size"])
    epochs = args.epochs or int(s["epochs"])

    streaming = bool(ds.get("streaming", False))
    train_dataset, _ = load_magicbrush_masked(
        name=ds.get("name", "osunlp/MagicBrush"),
        resolution=int(ds["resolution"]),
        streaming=streaming,
    )
    if streaming:
        train_dataset = train_dataset.shuffle(buffer_size=int(ds.get("shuffle_buffer_size", 64)), seed=seed)
    else:
        train_dataset = train_dataset.shuffle(seed=seed)
    loader = DataLoader(train_dataset, batch_size=batch_size, collate_fn=collate_batch)

    model = MaskedInstructPix2PixModel(
        model_id=ms["pretrained"],
        device=device,
        source_drop_rate=float(s.get("source_drop_rate", 0.0)),
        instruction_drop_rate=float(s.get("instruction_drop_rate", 0.0)),
        mask_drop_rate=args.mask_drop_rate,
    )
    if args.conv_in_only:
        model.unet.requires_grad_(False)
        model.unet.conv_in.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        [p for p in model.unet.parameters() if p.requires_grad],
        lr=float(s["learning_rate"]),
        weight_decay=float(s["weight_decay"]),
    )
    scaler = torch.amp.GradScaler(device.type, enabled=precision == "fp16")
    autocast_dtype = torch.float16 if precision == "fp16" else torch.bfloat16

    out = Path(args.output_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    model.train()
    model.vae.eval()
    model.text_encoder.eval()
    optimizer.zero_grad(set_to_none=True)

    steps = 0
    done = False
    for epoch in range(1, epochs + 1):
        total, batches, pending = 0.0, 0, 0
        for batch in tqdm(loader, desc=f"Epoch {epoch}/{epochs}"):
            ctx = (torch.autocast(device_type=device.type, dtype=autocast_dtype)
                   if precision != "no" else nullcontext())
            with ctx:
                loss = model(
                    batch["source"].to(device),
                    batch["target"].to(device),
                    batch["instruction"],
                    batch["mask"].to(device),
                )
            scaler.scale(loss / accumulation).backward()
            total += loss.detach().item()
            batches += 1
            pending += 1
            if pending == accumulation:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                pending = 0
            steps += 1
            if args.max_steps and steps >= args.max_steps:
                done = True
                break

        if pending:
            for p in model.unet.parameters():
                if p.grad is not None:
                    p.grad.mul_(accumulation / pending)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        if batches == 0:
            raise RuntimeError("The training dataset yielded no batches.")
        model.save_model(out / f"epoch-{epoch}" / "unet")
        print(f"Epoch {epoch}: mean loss {total / batches:.4f}")
        if done:
            break

    model.save_model(out / "final" / "unet")
    print(f"Saved final UNet to {out / 'final' / 'unet'}")


def load_components(unet_path=None, base=BASE, device=None):
    device = device or get_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder", torch_dtype=dtype).to(device)
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae", torch_dtype=dtype).to(device)
    if unet_path:
        unet = UNet2DConditionModel.from_pretrained(unet_path, torch_dtype=dtype)
    else:
        unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", torch_dtype=dtype)
    return {
        "tokenizer": tokenizer,
        "text_encoder": text_encoder.eval(),
        "vae": vae.eval(),
        "unet": unet.to(device).eval(),
        "scheduler": EulerAncestralDiscreteScheduler.from_pretrained(base, subfolder="scheduler"),
    }


def encode_text(c, text):
    tok = c["tokenizer"]
    ids = tok(
        text,
        padding="max_length",
        max_length=tok.model_max_length,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(c["unet"].device)
    return c["text_encoder"](ids)[0]


def work_size(w, h, long_side):
    scale = long_side / max(w, h)
    nw = max(8, int(round(w * scale / 8)) * 8)
    nh = max(8, int(round(h * scale / 8)) * 8)
    return nw, nh


@torch.no_grad()
def text_to_mask(image, region, threshold=0.4, grow=8):
    processor = CLIPSegProcessor.from_pretrained(CLIPSEG)
    model = CLIPSegForImageSegmentation.from_pretrained(CLIPSEG).eval()
    inputs = processor(text=[region], images=[image.convert("RGB")], padding=True, return_tensors="pt")
    logits = model(**inputs).logits
    logits = logits.reshape(-1, *logits.shape[-2:])[:1]
    prob = torch.sigmoid(logits)[None].float()
    prob = F.interpolate(prob, size=(image.height, image.width), mode="bilinear", align_corners=False)
    m = (prob > threshold).float()
    if m.sum() == 0:
        raise ValueError(
            f'Nothing matched "{region}". Try different words or a lower --threshold (for example 0.3).'
        )
    if grow > 0:
        m = F.max_pool2d(m, kernel_size=2 * grow + 1, stride=1, padding=grow)
    return Image.fromarray((m[0, 0].numpy() * 255).astype(np.uint8))


def erase_region(img, mask, ring=15):
    arr = np.array(img).astype(np.float32)
    inside = np.array(mask) > 127
    wide = np.array(mask.filter(ImageFilter.MaxFilter(2 * ring + 1))) > 127
    around = wide & ~inside
    color = arr[around].mean(axis=0) if around.any() else arr.mean(axis=(0, 1))
    arr[inside] = color
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


@torch.no_grad()
def masked_edit(c, image, mask, instruction, steps=30, text_guidance=7.5,
                image_guidance=1.5, seed=0, long_side=512, enforce=True, feather=3,
                erase=False):
    unet, vae, sched = c["unet"], c["vae"], c["scheduler"]
    device, dtype = unet.device, unet.dtype
    sf = vae.config.scaling_factor
    use_channel = unet.config.in_channels == 9

    orig = image.convert("RGB")
    W, H = orig.size
    full_mask = mask.convert("L")
    if full_mask.size != (W, H):
        full_mask = full_mask.resize((W, H), Image.NEAREST)

    nw, nh = work_size(W, H, long_side)
    work_img = orig.resize((nw, nh), Image.BICUBIC)
    work_mask = full_mask.resize((nw, nh), Image.NEAREST).point(lambda p: 255 if p > 127 else 0)

    def to_tensor(pil):
        return (torch.from_numpy(np.array(pil)).float().div(127.5).sub(1)
                .permute(2, 0, 1)[None].to(device, dtype))

    m_px = torch.from_numpy((np.array(work_mask) > 127).astype(np.float32))[None, None].to(device, dtype)

    orig_lat = vae.encode(to_tensor(work_img)).latent_dist.mode()
    if erase:
        img_lat = vae.encode(to_tensor(erase_region(work_img, work_mask))).latent_dist.mode()
    else:
        img_lat = orig_lat
    src = orig_lat * sf
    m = F.interpolate(m_px, size=img_lat.shape[-2:], mode="nearest")

    img_cat = torch.cat([img_lat, img_lat, torch.zeros_like(img_lat)])
    m_cat = torch.cat([m, m, m])
    embeds = torch.cat([encode_text(c, instruction), encode_text(c, ""), encode_text(c, "")])

    sched.set_timesteps(steps, device=device)
    timesteps = sched.timesteps

    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(img_lat.shape, generator=gen).to(device, dtype)
    latents = noise * sched.init_noise_sigma

    for i, t in enumerate(timesteps):
        inp = sched.scale_model_input(torch.cat([latents] * 3), t)
        parts = [inp, img_cat] + ([m_cat] if use_channel else [])
        eps = unet(torch.cat(parts, dim=1), t, encoder_hidden_states=embeds).sample
        e_text, e_img, e_unc = eps.chunk(3)
        eps = e_unc + image_guidance * (e_img - e_unc) + text_guidance * (e_text - e_img)
        latents = sched.step(eps, t, latents).prev_sample

        if enforce:
            ref = sched.add_noise(src, noise, timesteps[i + 1:i + 2]) if i + 1 < len(timesteps) else src
            latents = m * latents + (1 - m) * ref

    out = vae.decode(latents / sf).sample
    out = (out / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
    result = Image.fromarray((out * 255).astype(np.uint8)).resize((W, H), Image.LANCZOS)

    blend = full_mask.point(lambda p: 255 if p > 127 else 0)
    if feather > 0:
        blend = blend.filter(ImageFilter.GaussianBlur(feather))
    return Image.composite(result, orig, blend)


def inpaint_edit(image, mask, prompt, model_id=INPAINT, steps=30, guidance=7.5,
                 seed=0, long_side=512, feather=3):
    device = get_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        model_id, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False
    ).to(device)
    pipe.enable_attention_slicing()

    orig = image.convert("RGB")
    W, H = orig.size
    full_mask = mask.convert("L")
    if full_mask.size != (W, H):
        full_mask = full_mask.resize((W, H), Image.NEAREST)

    nw, nh = work_size(W, H, long_side)
    work_img = orig.resize((nw, nh), Image.BICUBIC)
    work_mask = full_mask.resize((nw, nh), Image.NEAREST).point(lambda p: 255 if p > 127 else 0)

    generator = torch.Generator().manual_seed(seed)
    out = pipe(
        prompt=prompt,
        image=work_img,
        mask_image=work_mask,
        height=nh,
        width=nw,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=generator,
    ).images[0]
    result = out.resize((W, H), Image.LANCZOS)

    blend = full_mask.point(lambda p: 255 if p > 127 else 0)
    if feather > 0:
        blend = blend.filter(ImageFilter.GaussianBlur(feather))
    return Image.composite(result, orig, blend)

def binary_full_mask(mask, size):
    """The mask exactly as masked_edit uses it: resized to the image, then 0/255."""
    mask = mask.convert("L")
    if mask.size != size:
        mask = mask.resize(size, Image.NEAREST)
    return mask.point(lambda p: 255 if p > 127 else 0)


def red_overlay(image, mask):
    tint = Image.blend(image, Image.new("RGB", image.size, (255, 0, 0)), 0.5)
    return Image.composite(tint, image, mask)


def side_by_side(images, height=None):
    height = height or images[0].height
    images = [im.resize((round(im.width * height / im.height), height)) for im in images]
    sheet = Image.new("RGB", (sum(im.width for im in images), height), "white")
    x = 0
    for im in images:
        sheet.paste(im, (x, 0))
        x += im.width
    return sheet


def change_report(out, orig, full_mask, feather):
    """Mean change inside the mask, and mean/max change fully outside the feathered edge."""
    diff = np.abs(np.asarray(out, np.float32) - np.asarray(orig, np.float32)).mean(axis=2)
    inside = np.asarray(full_mask) > 127
    blend = full_mask.filter(ImageFilter.GaussianBlur(feather)) if feather > 0 else full_mask
    outside = np.asarray(blend) == 0
    out_mean = float(diff[outside].mean()) if outside.any() else 0.0
    out_max = float(diff[outside].max()) if outside.any() else 0.0
    return float(diff[inside].mean()), out_mean, out_max


def run_tests(args, ap):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")

    if args.mask:
        mask = Image.open(args.mask)
    elif args.region:
        mask = text_to_mask(image, args.region, args.threshold, args.grow)
        mask.save(out_dir / "0_region_mask.png")
        print(f'[0] mask from region "{args.region}" saved')
    else:
        ap.error("give --region (words describing where to edit) or --mask (a mask file)")

    if args.instruction:
        instruction = args.instruction
    elif args.change_to:
        instruction = f"turn {args.region or 'it'} into {args.change_to}"
    else:
        ap.error("give --change_to (what to change it to) or --instruction (a full sentence)")

    # Test 1: does the mask cover the right area? (no editing model needed)
    if mask.size != image.size:
        print(f"[1] WARNING: mask is {mask.size} but image is {image.size}; masked_edit "
              "stretches it to fit, so it may not line up. Check the overlay.")
    full_mask = binary_full_mask(mask, image.size)
    red_overlay(image, full_mask).save(out_dir / "1_overlay.png")
    coverage = np.mean(np.asarray(full_mask) > 127)
    print(f"[1] overlay saved; mask covers {coverage:.1%} of the image")
    if coverage == 0:
        print("    FAIL: the mask is empty")
        sys.exit(1)
    if args.overlay_only:
        return

    comps = load_components(args.unet, args.model_id)
    print("instruction:", instruction)
    kw = dict(steps=args.steps, text_guidance=args.text_guidance,
              image_guidance=args.image_guidance, seed=args.seed, long_side=args.size,
              enforce=not args.no_enforce, feather=args.feather, erase=args.erase)

    # Test 2: nothing outside the mask should change, and something inside should
    failed = False
    out = masked_edit(comps, image, mask, instruction, **kw)
    out.save(out_dir / "2_edit.png")
    inside, outside, worst = change_report(out, image, full_mask, args.feather)
    print(f"[2] inside change {inside:6.2f}   outside mean {outside:5.2f}   "
          f"outside max {worst:5.1f}   (output {out.width}x{out.height})")
    if out.size != image.size:
        print("    FAIL: output size differs from the input")
        failed = True
    if worst != 0:
        print("    FAIL: pixels outside the mask changed")
        failed = True
    if inside < 1.0:
        print("    note: almost no change inside the mask; the edit may not have happened")

    # Test 3: with the mask vs. the whole image editable
    whole = Image.new("L", image.size, 255)
    whole_out = masked_edit(comps, image, whole, instruction, **{**kw, "erase": False})
    side_by_side([image, out, whole_out]).save(out_dir / "3_masked_vs_whole.png")
    print("[3] saved input | with mask | whole image editable")

    # Test 4: --erase off vs. on
    erase_off = masked_edit(comps, image, mask, instruction, **{**kw, "erase": False})
    erase_on = masked_edit(comps, image, mask, instruction, **{**kw, "erase": True})
    side_by_side([image, erase_off, erase_on]).save(out_dir / "4_erase_off_vs_on.png")
    print("[4] saved input | erase off | erase on")

    # Test 5: guidance sweep
    if not args.skip_sweep:
        image_scales = [float(v) for v in args.image_scales.split(",")]
        text_scales = [float(v) for v in args.text_scales.split(",")]
        grid = tw = th = None
        for r, ig in enumerate(image_scales):
            for c, tg in enumerate(text_scales):
                cell = masked_edit(comps, image, mask, instruction,
                                   **{**kw, "image_guidance": ig, "text_guidance": tg})
                cell.thumbnail((args.thumb, args.thumb))
                if grid is None:
                    tw, th = cell.size
                    grid = Image.new("RGB", (tw * len(text_scales), th * len(image_scales)),
                                     "white")
                grid.paste(cell, (c * tw, r * th))
                print(f"[5] image_guidance={ig} text_guidance={tg} done")
        grid.save(out_dir / "5_guidance_sweep.png")
        print(f"[5] saved sweep; rows image_guidance {image_scales}, "
              f"cols text_guidance {text_scales}")

    print("results in", out_dir.resolve())
    if failed:
        sys.exit(1)

def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--config", type=Path, default=ROOT / "configs/baseline.yaml")
    tr.add_argument("--output_dir", default="checkpoints/masked")
    tr.add_argument("--device", default=None)
    tr.add_argument("--batch_size", type=int, default=None)
    tr.add_argument("--epochs", type=int, default=None)
    tr.add_argument("--max_steps", type=int, default=0)
    tr.add_argument("--mask_drop_rate", type=float, default=0.1)
    tr.add_argument("--conv_in_only", action="store_true")

    ed = sub.add_parser("edit")
    ed.add_argument("--image", default=str(here / "image.jpg"))
    ed.add_argument("--region", default=None)
    ed.add_argument("--change_to", default=None)
    ed.add_argument("--mask", default=None)
    ed.add_argument("--instruction", default=None)
    ed.add_argument("--unet", default=None)
    ed.add_argument("--model_id", default=BASE)
    ed.add_argument("--out", default=str(here / "masked_out.png"))
    ed.add_argument("--steps", type=int, default=30)
    ed.add_argument("--size", type=int, default=512)
    ed.add_argument("--seed", type=int, default=0)
    ed.add_argument("--text_guidance", type=float, default=7.5)
    ed.add_argument("--image_guidance", type=float, default=1.5)
    ed.add_argument("--threshold", type=float, default=0.4)
    ed.add_argument("--grow", type=int, default=8)
    ed.add_argument("--feather", type=float, default=3)
    ed.add_argument("--no_enforce", action="store_true")
    ed.add_argument("--erase", action="store_true")
    ed.add_argument("--engine", choices=["instruct", "inpaint"], default="instruct")
    ed.add_argument("--inpaint_model", default=INPAINT)

    te = sub.add_parser("test", help="check a masked edit (instruct engine); results in --out_dir")
    te.add_argument("--image", required=True)
    te.add_argument("--region", default=None)
    te.add_argument("--change_to", default=None)
    te.add_argument("--mask", default=None)
    te.add_argument("--instruction", default=None)
    te.add_argument("--unet", default=None)
    te.add_argument("--model_id", default=BASE)
    te.add_argument("--out_dir", default=str(here / "edit_tests"))
    te.add_argument("--steps", type=int, default=30)
    te.add_argument("--size", type=int, default=512)
    te.add_argument("--seed", type=int, default=0)
    te.add_argument("--text_guidance", type=float, default=7.5)
    te.add_argument("--image_guidance", type=float, default=1.5)
    te.add_argument("--threshold", type=float, default=0.4)
    te.add_argument("--grow", type=int, default=8)
    te.add_argument("--feather", type=float, default=3)
    te.add_argument("--no_enforce", action="store_true")
    te.add_argument("--erase", action="store_true")
    te.add_argument("--overlay_only", action="store_true",
                    help="only check the mask overlay (no editing model download)")
    te.add_argument("--skip_sweep", action="store_true", help="skip the 9-edit guidance grid")
    te.add_argument("--image_scales", default="1.0,1.25,1.5")
    te.add_argument("--text_scales", default="5,7.5,10")
    te.add_argument("--thumb", type=int, default=256, help="guidance grid thumbnail size")

    args = ap.parse_args()
    if args.cmd == "train":
        train(args)
        return
    if args.cmd == "test":
        run_tests(args, ap)
        return

    image = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
    out_path = Path(args.out)

    if args.mask:
        mask = Image.open(args.mask)
    elif args.region:
        mask = text_to_mask(image, args.region, args.threshold, args.grow)
        mask_path = out_path.with_name(out_path.stem + "_mask.png")
        mask.save(mask_path)
        print(f"saved mask {mask_path}")
    else:
        ap.error("give --region (words describing where to edit) or --mask (a mask file)")

    if args.engine == "inpaint":
        prompt = args.change_to or args.instruction
        if not prompt:
            ap.error("give --change_to (what should appear in the masked area)")
        result = inpaint_edit(
            image, mask, prompt, args.inpaint_model,
            steps=args.steps, guidance=args.text_guidance, seed=args.seed,
            long_side=args.size, feather=args.feather,
        )
        result.save(out_path)
        print(f"saved {out_path} at {result.size[0]}x{result.size[1]} (input was {image.size[0]}x{image.size[1]})")
        return

    if args.instruction:
        instruction = args.instruction
    elif args.change_to:
        instruction = f"turn {args.region or 'it'} into {args.change_to}"
    else:
        ap.error("give --change_to (what to change it to) or --instruction (a full sentence)")

    comps = load_components(args.unet, args.model_id)
    result = masked_edit(
        comps, image, mask, instruction,
        steps=args.steps, text_guidance=args.text_guidance, image_guidance=args.image_guidance,
        seed=args.seed, long_side=args.size, enforce=not args.no_enforce, feather=args.feather,
        erase=args.erase,
    )
    result.save(out_path)
    print(f"saved {out_path} at {result.size[0]}x{result.size[1]} (input was {image.size[0]}x{image.size[1]})")


if __name__ == "__main__":
    main()