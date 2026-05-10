import argparse
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor


DEFAULT_MODEL = "Qwen/Qwen3.6-35B-A3B"
QUESTION = 'Does any frame appear AI-generated? Answer only "yes" or "no".'


def load_frames(frame_dir: Path) -> list[Image.Image]:
    """Load image frames from directory."""
    frame_paths = sorted(
        p for p in frame_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )

    if not frame_paths:
        raise ValueError(f"No image frames found in {frame_dir}")

    return [Image.open(p).convert("RGB") for p in frame_paths]


def build_messages(frames: list[Image.Image]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "image", "image": frame} for frame in frames]
    content.append({"type": "text", "text": f"I have {len(frames)} video frames.\nQuestion: {QUESTION}"})
    return [{"role": "user", "content": content}]


def parse_prediction(text: str) -> str:
    normalized = text.strip().lower()
    first_word = normalized.split(maxsplit=1)[0].strip('.,:;!?"\'') if normalized else ""
    if first_word in {"yes", "no"}:
        return first_word
    raise ValueError(f"Could not parse model output as yes/no: {text!r}")


def log(message: str) -> None:
    print(message, file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with a LoRA-fine-tuned Qwen image-text model.")
    parser.add_argument("--frame-dir", type=Path, required=True, help="Directory containing frame images.")
    parser.add_argument("--base-model", type=str, default=DEFAULT_MODEL, help="Base image-text model name or path.")
    parser.add_argument("--lora-adapter", type=Path, required=True, help="Path to LoRA adapter directory.")
    parser.add_argument("--max-new-tokens", type=int, default=8, help="Maximum tokens to generate.")
    args = parser.parse_args()

    if not args.frame_dir.exists() or not args.frame_dir.is_dir():
        raise FileNotFoundError(f"Frame directory not found: {args.frame_dir}")
    if not args.lora_adapter.exists():
        raise FileNotFoundError(f"LoRA adapter not found: {args.lora_adapter}")

    log(f"Loading frames from {args.frame_dir}")
    frames = load_frames(args.frame_dir)
    log(f"Loaded {len(frames)} frames")

    log(f"Loading processor and base model: {args.base_model}")
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )

    log(f"Loading LoRA adapter: {args.lora_adapter}")
    model = PeftModel.from_pretrained(model, str(args.lora_adapter))
    model.eval()

    messages = build_messages(frames)
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )

    generated_ids = outputs[0, inputs["input_ids"].shape[-1] :]
    prediction = processor.decode(generated_ids, skip_special_tokens=True)
    print(parse_prediction(prediction))


if __name__ == "__main__":
    main()
