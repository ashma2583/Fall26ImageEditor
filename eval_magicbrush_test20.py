"""Compare our UltraEdit checkpoint with released InstructPix2Pix on MagicBrush test."""

import argparse
import csv
import os
from itertools import islice
from pathlib import Path
from textwrap import wrap

import torch
import yaml
from datasets import Image as DatasetImage, load_dataset
from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionInstructPix2PixPipeline
from PIL import Image, ImageDraw

from inference import prepare_conditioning, sample_image
from models.baseline import InstructPix2PixModel
from paths import experiment_output_dir, has_saved_unet


ROOT = Path(__file__).resolve().parent
CELL_LABEL_HEIGHT = 32


def test_cases(settings, resolution):
    dataset = load_dataset(
        settings["dataset_name"], data_files={"test": "data/test-*"},
        split=settings["split"], streaming=True, token=os.getenv("HF_TOKEN"),
    )
    for column in ("source_img", "target_img", "mask_img"):
        dataset = dataset.cast_column(column, DatasetImage(decode=False))
    dataset = dataset.filter(lambda row: int(row["turn_index"]) == 1)
    dataset = dataset.shuffle(buffer_size=256, seed=int(settings["selection_seed"]))
    rows = list(islice(dataset, int(settings["examples"])))
    if len(rows) != int(settings["examples"]):
        raise RuntimeError(f"Only {len(rows)} first-turn test examples were available")
    decoder = DatasetImage()
    cases = []
    for row in rows:
        source = decoder.decode_example(row["source_img"]).convert("RGB")
        target = decoder.decode_example(row["target_img"]).convert("RGB")
        source = source.resize((resolution, resolution), Image.Resampling.BILINEAR)
        target = target.resize((resolution, resolution), Image.Resampling.BILINEAR)
        cases.append((str(row["img_id"]), row["instruction"], source, target))
    if len({case[0] for case in cases}) != len(cases):
        raise RuntimeError("Selected examples contain duplicate edit sessions")
    return cases


def save_grid(path, source, target, results, instruction, img_id):
    resolution = source.width
    width = 4 * resolution
    cell_height = resolution + CELL_LABEL_HEIGHT
    header_height = 58
    canvas = Image.new("RGB", (width, header_height + len(results) * cell_height), "white")
    draw = ImageDraw.Draw(canvas)
    for line, value in enumerate(wrap(f"MagicBrush test {img_id}: {instruction}", width=125)[:3]):
        draw.text((8, 5 + line * 17), value, fill="black")
    for row_index, (setting, ours, reference) in enumerate(results):
        y = header_height + row_index * cell_height
        for column, (image, label) in enumerate((
            (source, "Source"), (target, "Target"),
            (ours, f"Ours: text {setting['instruction_guidance']:g}, source {setting['source_guidance']:g}"),
            (reference, f"IP2P: text {setting['instruction_guidance']:g}, source {setting['source_guidance']:g}"),
        )):
            x = column * resolution
            canvas.paste(image, (x, y))
            draw.text((x + 5, y + resolution + 5), label, fill="black")
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--eval-config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = yaml.safe_load(args.eval_config.read_text(encoding="utf-8"))
    if settings["split"] != "test":
        raise ValueError("This comparison must use the MagicBrush test split")
    resolution = int(config["dataset"]["resolution"])
    if resolution % 8 or resolution < 8:
        raise ValueError("Resolution must be a positive multiple of eight")
    cases = test_cases(settings, resolution)
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")

    root = experiment_output_dir(config, ROOT)
    checkpoint = root / f"epoch-{int(settings['checkpoint_epoch'])}" / "unet"
    if not has_saved_unet(checkpoint):
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    model = InstructPix2PixModel(
        model_id=config["model"]["pretrained"], device="cpu",
        source_drop_rate=0.0, instruction_drop_rate=0.0,
        model_path=str(checkpoint),
    )
    model.eval().to(device="cuda", dtype=torch.float32)
    reference = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        settings["reference_model"], torch_dtype=torch.float32,
        safety_checker=None, requires_safety_checker=False,
    ).to("cuda")
    reference.scheduler = EulerAncestralDiscreteScheduler.from_config(reference.scheduler.config)
    reference.set_progress_bar_config(disable=True)

    output_dir = root / "evaluation" / settings["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("index", "img_id", "instruction", "split", "steps", "seed",
                         "setting", "instruction_guidance", "source_guidance", "grid"))
        for index, (img_id, instruction, source, target) in enumerate(cases):
            conditioning = prepare_conditioning(model, source, instruction)
            seed = int(settings["selection_seed"]) + 10000 + index
            results = []
            filename = f"test-{index:02d}-session-{img_id}.png"
            for setting in settings["settings"]:
                text = float(setting["instruction_guidance"])
                image = float(setting["source_guidance"])
                steps = int(settings["steps"])
                ours = sample_image(model, conditioning, steps, text, image, seed, progress=False)
                released = reference(
                    prompt=instruction, image=source, num_inference_steps=steps,
                    guidance_scale=text, image_guidance_scale=image,
                    generator=torch.Generator(device="cpu").manual_seed(seed),
                ).images[0].convert("RGB")
                if ours.size != source.size or released.size != source.size:
                    raise ValueError("Generated image size differs from the source")
                results.append((setting, ours, released))
                writer.writerow((index, img_id, instruction, settings["split"], steps, seed,
                                 setting["name"], text, image, filename))
                handle.flush()
            save_grid(output_dir / filename, source, target, results, instruction, img_id)
            print(f"Saved comparison {index + 1}/{len(cases)}: {filename}", flush=True)
    print(f"Completed {len(cases)} MagicBrush test comparisons in {output_dir}", flush=True)


if __name__ == "__main__":
    main()
