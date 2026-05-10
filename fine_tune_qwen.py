import argparse
import base64
import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments
from peft import LoraConfig, TaskType, get_peft_model


DEFAULT_MODEL = "Qwen/Qwen3.6-35B-A3B"
QUESTION = 'Does any frame appear AI-generated? Answer only "yes" or "no".'


@dataclass
class FrameExample:
    images: list[Image.Image]
    label: str


def decode_image(data_url: str) -> Image.Image:
    if not data_url.startswith("data:image"):
        raise ValueError("Expected a data:image base64 URL")

    base64_str = data_url.split(",", 1)[1]
    img_bytes = base64.b64decode(base64_str)
    return Image.open(BytesIO(img_bytes)).convert("RGB")


def build_user_content(images: list[Image.Image]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": f"I have {len(images)} video frames.\nQuestion: {QUESTION}"})
    return content


def build_messages(example: FrameExample, include_answer: bool) -> list[dict[str, Any]]:
    messages = [{"role": "user", "content": build_user_content(example.images)}]
    if include_answer:
        messages.append({"role": "assistant", "content": example.label})
    return messages


def normalize_label(raw_label: Any, idx: int) -> str:
    if isinstance(raw_label, bool):
        return "yes" if raw_label else "no"
    if isinstance(raw_label, str):
        normalized = raw_label.strip().lower()
        if normalized in {"yes", "true"}:
            return "yes"
        if normalized in {"no", "false"}:
            return "no"
    raise ValueError(f"Expected label to be a boolean or yes/no in example {idx}, got: {raw_label!r}")


class FrameClassificationDataset(Dataset):
    def __init__(self, jsonl_path: Path):
        self.examples = []

        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.examples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> FrameExample:
        example = self.examples[idx]
        images = [decode_image(img_data) for img_data in example.get("images", [])]
        if not images:
            raise ValueError(f"No images found in example {idx}")

        return FrameExample(images=images, label=normalize_label(example.get("label"), idx))


class QwenImageTextCollator:
    def __init__(self, processor: AutoProcessor, max_length: int | None = None, debug_first_batch: bool = False):
        self.processor = processor
        self.max_length = max_length
        self.debug_first_batch = debug_first_batch
        self._printed_debug = False
        self.pad_token_id = getattr(processor, "tokenizer", processor).pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = getattr(processor, "tokenizer", processor).eos_token_id

    def _encode(self, messages: list[dict[str, Any]], add_generation_prompt: bool) -> dict[str, torch.Tensor]:
        encoded = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        if self.max_length is not None and encoded["input_ids"].shape[-1] > self.max_length:
            encoded["input_ids"] = encoded["input_ids"][:, -self.max_length :]
            encoded["attention_mask"] = encoded["attention_mask"][:, -self.max_length :]
        return encoded

    def __call__(self, examples: list[FrameExample]) -> dict[str, torch.Tensor]:
        encoded_examples = []

        for example in examples:
            prompt_inputs = self._encode(build_messages(example, include_answer=False), add_generation_prompt=True)
            full_inputs = self._encode(build_messages(example, include_answer=True), add_generation_prompt=False)

            if self.debug_first_batch and not self._printed_debug:
                self._print_debug(example, full_inputs)
                self._printed_debug = True

            input_ids = full_inputs["input_ids"].squeeze(0)
            attention_mask = full_inputs["attention_mask"].squeeze(0)
            labels = input_ids.clone()

            prompt_len = min(prompt_inputs["input_ids"].shape[-1], labels.shape[-1])
            labels[:prompt_len] = -100
            labels[attention_mask == 0] = -100

            full_inputs["input_ids"] = input_ids
            full_inputs["attention_mask"] = attention_mask
            full_inputs["labels"] = labels
            encoded_examples.append(full_inputs)

        return self._collate(encoded_examples)

    def _print_debug(self, example: FrameExample, encoded: dict[str, torch.Tensor]) -> None:
        image_grid_thw = encoded.get("image_grid_thw")
        grid = image_grid_thw.squeeze(0) if image_grid_thw is not None and image_grid_thw.dim() == 3 else image_grid_thw

        approx_visual_tokens = None
        if grid is not None:
            approx_visual_tokens = int(torch.prod(grid.to(torch.long), dim=-1).sum().item())

        print(
            {
                "num_frames": len(example.images),
                "input_tokens": int(encoded["input_ids"].shape[-1]),
                "pixel_values_shape": tuple(encoded["pixel_values"].shape) if "pixel_values" in encoded else None,
                "image_grid_thw": grid.tolist() if grid is not None else None,
                "approx_visual_tokens": approx_visual_tokens,
            }
        )

    def _collate(self, encoded_examples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        batch = {
            "input_ids": pad_sequence(
                [item["input_ids"] for item in encoded_examples],
                batch_first=True,
                padding_value=self.pad_token_id,
            ),
            "attention_mask": pad_sequence(
                [item["attention_mask"] for item in encoded_examples],
                batch_first=True,
                padding_value=0,
            ),
            "labels": pad_sequence(
                [item["labels"] for item in encoded_examples],
                batch_first=True,
                padding_value=-100,
            ),
        }

        handled = {"input_ids", "attention_mask", "labels"}
        for key in encoded_examples[0]:
            if key in handled:
                continue
            values = [item[key].squeeze(0) if item[key].dim() > 0 and item[key].shape[0] == 1 else item[key] for item in encoded_examples]
            if key in {"pixel_values", "image_grid_thw", "video_grid_thw"}:
                batch[key] = torch.cat(values, dim=0)
            else:
                batch[key] = torch.stack(values)

        return batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3.6 image-text model with LoRA for AI-generated frame detection.")
    parser.add_argument("--training-file", type=Path, required=True, help="Local JSONL training file path.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Base image-text model name or path.")
    parser.add_argument("--output-dir", type=Path, default=Path("./qwen-lora-output"), help="Output directory for LoRA adapters.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of fine-tuning epochs.")
    parser.add_argument("--batch-size", type=int, default=1, help="Training batch size.")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4, help="Gradient accumulation steps.")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--lora-r", type=int, default=8, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout.")
    parser.add_argument("--target-modules", type=str, default="q_proj,v_proj", help="Comma-separated LoRA target module names.")
    parser.add_argument("--max-length", type=int, default=None, help="Optional maximum token length.")
    parser.add_argument("--debug-first-batch", action="store_true", help="Print token and image-grid stats for the first training example.")
    args = parser.parse_args()

    if not args.training_file.exists():
        raise FileNotFoundError(f"Training file not found: {args.training_file}")

    print(f"Loading processor and model: {args.model}")
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )

    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None and tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=[module.strip() for module in args.target_modules.split(",") if module.strip()],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print(f"Loading dataset from {args.training_file}")
    train_dataset = FrameClassificationDataset(args.training_file)
    print(f"Loaded {len(train_dataset)} examples")

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=100,
        weight_decay=0.01,
        logging_steps=10,
        save_steps=100,
        save_total_limit=3,
        remove_unused_columns=False,
        push_to_hub=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=QwenImageTextCollator(
            processor,
            max_length=args.max_length,
            debug_first_batch=args.debug_first_batch,
        ),
    )

    print("Starting fine-tuning...")
    trainer.train()
    trainer.save_model(str(args.output_dir))
    processor.save_pretrained(str(args.output_dir))
    print(f"Fine-tuning complete. LoRA adapters saved to {args.output_dir}")


if __name__ == "__main__":
    main()
