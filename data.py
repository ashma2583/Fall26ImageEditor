import os
import re
import math
import threading
from functools import partial
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from datasets import Image, load_dataset
from torchvision import transforms


# The turn-1 image cache sits under MDST_OUTPUT_ROOT on the cluster, beside checkpoints.
CACHE_DIR = Path(os.environ.get("MDST_OUTPUT_ROOT") or Path(__file__).resolve().parent) / "data"

EDIT_CATEGORIES = (
    "Add",
    "Change Global",
    "Change Local",
    "Change Color",
    "Transform Global",
    "Transform Local",
    "Replace",
    "Turn",
    "Others",
)

ULTRAEDIT_SCORE_FIELDS = frozenset({
    "clip_sim_image", "clip_sim_source", "clip_sim_target", "clip_sim_dir",
    "dinov2_sim", "ssim",
})


def categorize_instruction(instruction):
    """Assign an approximate UltraEdit edit type from its instruction text.

    UltraEdit's public rows do not include the paper's edit-type labels, so this
    uses transparent keyword rules. Ambiguous or unmatched instructions fall
    back to ``Others``.
    """
    prompt = instruction.casefold()

    if re.search(r"\b(add|insert|include|introduce|place|put|attach)\b", prompt):
        return "Add"
    if re.search(r"\b(replace|swap|substitute|exchange)\b", prompt):
        return "Replace"

    whole_image = re.search(
        r"\b(whole|entire|overall|full)\s+(image|picture|photo|scene)\b"
        r"|\b(image|picture|photo)\s+as\s+a\s+whole\b",
        prompt,
    )
    global_scene = re.search(
        r"\b(background|scene|setting|landscape|weather|season|sky)\b"
        r"|\b(style|painting|cartoon|sketch|illustration)\s+style\b",
        prompt,
    )
    turn_into = re.search(r"\bturn\b.+\binto\b", prompt)

    if re.search(r"\b(color|colour|hue|tint|shade)\b", prompt):
        return "Change Color"
    if turn_into:
        if whole_image or global_scene:
            return "Transform Global"
        return "Turn"
    if re.search(r"\b(transform|convert)\b", prompt):
        return "Transform Global" if whole_image or global_scene else "Transform Local"
    if global_scene and re.search(r"\b(make|change|turn|transform|convert)\b", prompt):
        return "Transform Global"
    if whole_image or re.search(
        r"\b(blur|brighten|darken|sharpen|desaturate|grayscale|sepia)\b", prompt
    ):
        return "Change Global"
    if re.search(r"\b(change|modify|alter|remove|erase|adjust)\b", prompt):
        return "Change Local"
    return "Others"


def filter_edit_category(dataset, category):
    """Return a lazy dataset view containing one inferred edit category."""
    if category not in EDIT_CATEGORIES:
        raise ValueError(
            f"Unknown edit category {category!r}. Choose one of {EDIT_CATEGORIES}."
        )

    def matches(example):
        label = example.get("category")
        if label is None:
            instruction = example.get("instruction", example.get("edit_prompt", ""))
            label = categorize_instruction(instruction)
        return label == category

    return dataset.filter(matches)


def filter_ultraedit_scores(dataset, min_scores):
    """Apply minimum thresholds to published UltraEdit scores before image decode."""
    if not isinstance(min_scores, dict) or not min_scores:
        raise ValueError("dataset.min_scores must be a nonempty mapping")
    unknown = set(min_scores) - ULTRAEDIT_SCORE_FIELDS
    if unknown:
        raise ValueError(f"Unsupported UltraEdit score fields: {sorted(unknown)}")
    thresholds = {}
    for name, value in min_scores.items():
        if isinstance(value, bool):
            raise ValueError(f"dataset.min_scores.{name} must be a finite number")
        try:
            threshold = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"dataset.min_scores.{name} must be a finite number") from error
        if not math.isfinite(threshold):
            raise ValueError(f"dataset.min_scores.{name} must be a finite number")
        thresholds[name] = threshold

    def matches(example):
        for name, threshold in thresholds.items():
            value = example.get(name)
            if value is None:
                return False
            try:
                score = float(value)
            except (TypeError, ValueError):
                return False
            if not math.isfinite(score) or score < threshold:
                return False
        return True

    return dataset.filter(matches)


def load_magicbrush(resolution=256, streaming=False, name="osunlp/MagicBrush", include_original=False):
    """Load MagicBrush train/test splits.

    Rows yield `source` (the image this turn edits), `target` and `instruction`.
    With include_original=True they also yield `original`, the session's turn-1
    source image, for multi-turn models.
    """
    dataset = load_dataset(
        name,
        data_files={
            "train": "data/train-*",
            "test": "data/test-*",
        },
        streaming=streaming,
        token=os.getenv("HF_TOKEN"),
        verification_mode="no_checks",
    )

    transform = transforms.Compose([
        transforms.Resize((resolution, resolution)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])

    def to_tensor(img):
        return transform(img.convert("RGB"))

    def preprocess(batch):
        return {
            "source": [to_tensor(img) for img in batch["source_img"]],
            "target": [to_tensor(img) for img in batch["target_img"]],
            "instruction": batch["instruction"],
        }

    for split in dataset:
        if include_original and streaming:
            load_originals = partial(_first_turn_sources, name, split, resolution)
            dataset[split] = dataset[split].map(
                _streaming_preprocess_with_original(to_tensor, load_originals), batched=True, batch_size=16,
                remove_columns=["img_id", "turn_index", "source_img", "mask_img", "target_img"],
            )
        elif include_original:
            dataset[split].set_transform(_indexed_preprocess_with_original(dataset[split], to_tensor))
        elif streaming:
            dataset[split] = dataset[split].map(preprocess, batched=True, batch_size=16)
        else:
            dataset[split].set_transform(preprocess)

    return dataset["train"], dataset["test"]


def _first_turn_sources(name, split, resolution):
    """Return {img_id: uint8 [3, H, W]} of each session's turn-1 source, cached on disk."""
    path = CACHE_DIR / f"{name.replace('/', '_')}_{split}_originals_{resolution}.pt"
    if path.is_file():
        return torch.load(path)
    print(f"Collecting turn-1 images for {name} {split}; cached at {path}")
    rows = load_dataset(
        name,
        data_files={split: f"data/{split}-*"},
        streaming=True,
        token=os.getenv("HF_TOKEN"),
        verification_mode="no_checks",
    )[split].select_columns(["img_id", "turn_index", "source_img"])
    resize = transforms.Resize((resolution, resolution))
    originals = {}
    for row in rows:
        if row["turn_index"] == 1:
            image = np.array(resize(row["source_img"].convert("RGB")))
            originals[row["img_id"]] = torch.from_numpy(image).permute(2, 0, 1).contiguous()
    path.parent.mkdir(parents=True, exist_ok=True)
    # A per-process name, so concurrent jobs never write the same partial file.
    partial_path = path.with_suffix(f".{os.getpid()}.partial")
    torch.save(originals, partial_path)
    partial_path.replace(path)
    return originals


def _streaming_preprocess_with_original(to_tensor, load_originals):
    # A streamed dataset reads its shards in parallel threads and a shuffle reorders
    # them, so a session's turns do not arrive together. Each turn's original is
    # looked up by img_id instead, from a table built once behind a lock.
    originals = {}
    lock = threading.Lock()

    def preprocess(batch):
        with lock:
            if not originals:
                originals.update(load_originals())
        out = {"source": [], "target": [], "original": [], "instruction": []}
        rows = zip(batch["img_id"], batch["source_img"], batch["target_img"], batch["instruction"])
        for img_id, source_img, target_img, instruction in rows:
            original = originals.get(img_id)
            if original is None:
                # A session with no turn 1 in this split.
                continue
            out["source"].append(to_tensor(source_img))
            out["target"].append(to_tensor(target_img))
            # Same values as to_tensor: ToTensor's x / 255, then Normalize(0.5, 0.5).
            out["original"].append(original.float() / 127.5 - 1.0)
            out["instruction"].append(instruction)
        return out

    return preprocess


def _indexed_preprocess_with_original(split, to_tensor):
    # select_columns returns a new dataset, so it is untouched by set_transform.
    sources = split.select_columns(["source_img"])
    first_turn = {}
    for index, (img_id, turn) in enumerate(zip(split["img_id"], split["turn_index"])):
        if img_id not in first_turn or turn < first_turn[img_id][0]:
            first_turn[img_id] = (turn, index)

    def preprocess(batch):
        source = [to_tensor(img) for img in batch["source_img"]]
        original = [
            src if turn == 1 else to_tensor(sources[first_turn[img_id][1]]["source_img"])
            for src, img_id, turn in zip(source, batch["img_id"], batch["turn_index"])
        ]
        return {
            "source": source,
            "target": [to_tensor(img) for img in batch["target_img"]],
            "original": original,
            "instruction": batch["instruction"],
        }

    return preprocess


def load_ultraedit(
    resolution=256,
    streaming=True,
    name="BleachNick/UltraEdit_500k",
    split="FreeForm",
    edit_category=None,
    min_scores=None,
):
    """Load UltraEdit and expose rows in the format expected by the trainer.

    UltraEdit stores its source image, edited image, and instruction as
    ``source_image``, ``edited_image``, and ``edit_prompt``. This loader maps
    those fields to ``source``, ``target``, and ``instruction`` respectively.
    """
    dataset = load_dataset(
        name,
        split=split,
        streaming=streaming,
        token=os.getenv("HF_TOKEN"),
    )
    if edit_category is not None or min_scores is not None:
        # Rejected rows do not need PIL decoding or resizing. The public release
        # has no category labels, so these labels are inferred from edit_prompt.
        dataset = dataset.cast_column("source_image", Image(decode=False))
        dataset = dataset.cast_column("edited_image", Image(decode=False))
    if min_scores is not None:
        dataset = filter_ultraedit_scores(dataset, min_scores)
    if edit_category is not None:
        dataset = filter_edit_category(dataset, edit_category)

    transform = transforms.Compose(
        [
            transforms.Resize((resolution, resolution)),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ]
    )
    image_decoder = Image()

    def to_tensor(value):
        if isinstance(value, dict):
            value = image_decoder.decode_example(value)
        return transform(value.convert("RGB"))

    def preprocess(batch):
        return {
            "source": [to_tensor(img) for img in batch["source_image"]],
            "target": [to_tensor(img) for img in batch["edited_image"]],
            "instruction": batch["edit_prompt"],
            "category": [categorize_instruction(prompt) for prompt in batch["edit_prompt"]],
        }

    if streaming:
        dataset = dataset.map(preprocess, batched=True, batch_size=16)
    else:
        dataset.set_transform(preprocess)

    return dataset


def load_instructpix2pix(resolution=256, streaming=True,
                        name="timbrooks/instructpix2pix-clip-filtered"):
    """Load the original CLIP-filtered, single-turn InstructPix2Pix pairs."""
    dataset = load_dataset(
        name, split="train", streaming=streaming, token=os.getenv("HF_TOKEN")
    )
    transform = transforms.Compose([
        transforms.Resize((resolution, resolution)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])

    def preprocess(batch):
        return {
            "source": [transform(image.convert("RGB")) for image in batch["original_image"]],
            "target": [transform(image.convert("RGB")) for image in batch["edited_image"]],
            "instruction": batch["edit_prompt"],
        }

    if streaming:
        return dataset.map(
            preprocess, batched=True, batch_size=16,
            remove_columns=dataset.column_names,
        )
    dataset.set_transform(preprocess)
    return dataset


def load_magicbrush_validation(resolution=256, count=24, seed=42,
                               name="osunlp/MagicBrush"):
    """Materialize a fixed, small sample from MagicBrush's dev split."""
    dataset = load_dataset(
        name,
        data_files={"validation": "data/dev-*"},
        split="validation",
        streaming=True,
        token=os.getenv("HF_TOKEN"),
    ).shuffle(buffer_size=64, seed=seed)
    transform = transforms.Compose([
        transforms.Resize((resolution, resolution)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    examples = []
    for row in islice(dataset, count):
        examples.append({
            "source": transform(row["source_img"].convert("RGB")),
            "target": transform(row["target_img"].convert("RGB")),
            "instruction": row["instruction"],
            "img_id": row["img_id"],
        })
    if not examples:
        raise RuntimeError(f"No validation examples found in {name} dev split")
    return examples
