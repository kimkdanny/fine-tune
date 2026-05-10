# Qwen3.6 Fine-Tuning with LoRA for AI-Generated Frame Detection

This project provides a complete pipeline for fine-tuning the Qwen model with LoRA (Low-Rank Adaptation) to perform binary classification on whether any frame in a video sequence is AI-generated. The model processes actual image frames as multimodal input.

## Overview

- **Input**: several image frames from a video.
- **Task**: classify whether any frame is AI-generated.
- **Method**: Local fine-tuning with LoRA (parameter-efficient fine-tuning) on multimodal (image + text) data.
- **Model**: `Qwen/Qwen3.6-35B-A3B` or another image-text Qwen model.

## Files

- `dataset_prep.py` — builds JSONL training data with base64-encoded images from labeled frame sets.
- `fine_tune_qwen.py` — performs local LoRA fine-tuning using images and text prompts.
- `inference.py` — loads actual image frames, preprocesses them, and runs inference with the fine-tuned model.
- `requirements.txt` — Python dependencies.
- `.env.example` — environment variable template.

## Setup

1. Create a Python virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

**Note:** This includes `opencv-python` for video frame extraction.

## Data Layout

Prepare training data with MP4 video files in these directories:

```text
/Users/dannykim/aibenchmark/
  ai_videos/
    video1.mp4
    video2.mp4
    ...
  real_videos/
    video1.mp4
    video2.mp4
    ...
```

- `ai_videos/` — MP4 files containing AI-generated content (positive examples)
- `real_videos/` — MP4 files containing real content (negative examples)

## Workflow

### 1. Prepare Dataset

```bash
python dataset_prep.py \
  --ai-videos /Users/dannykim/aibenchmark/ai_videos \
  --real-videos /Users/dannykim/aibenchmark/real_videos \
  --output-file train.jsonl \
  --fps 1.0 \
  --max-frames 128
```

This extracts up to 128 frames sampled at 1 FPS from each MP4 file and generates a JSONL file with prompts, labels, and base64-encoded JPEG images. Each record includes:
- `prompt`: Text prompt describing the frame set
- `label`: "yes" or "no"
- `images`: Base64-encoded JPEG frame data extracted from the video
- `num_frames`: Number of frames extracted
- `video_path`: Original video file path

**Parameters:**
- `--fps`: Frames per second to extract (default: 1.0, meaning 1 frame per second)
- `--max-frames`: Maximum sampled frames to extract per video (default: 128)

### 2. Fine-tune with LoRA

```bash
python fine_tune_qwen.py \
  --training-file train.jsonl \
  --model Qwen/Qwen3.6-35B-A3B \
  --output-dir ./qwen-lora-output \
  --epochs 3 \
  --batch-size 1 \
  --learning-rate 1e-4 \
  --lora-r 8 \
  --lora-alpha 16
```

The fine-tuned LoRA adapters are saved to `--output-dir`. During training:
- Images and text are formatted as multimodal chat messages via `AutoProcessor`
- The model is loaded with `AutoModelForImageTextToText`
- Prompt tokens are masked so training supervises only the `yes` / `no` answer

### 3. Run Inference

```bash
python inference.py \
  --frame-dir /path/to/test/frames \
  --base-model Qwen/Qwen3.6-35B-A3B \
  --lora-adapter ./qwen-lora-output/checkpoint-XXX
```

Inference workflow:
- Load actual PNG/JPG/WEBP frames from directory
- Format frames and prompt with the same multimodal chat template used in training
- Print only `yes` or `no` to stdout

## Key Parameters

### LoRA Configuration

- `--lora-r` (default: 8) — rank of LoRA layer. Larger values increase model size and VRAM.
- `--lora-alpha` (default: 16) — scaling factor for LoRA weights. Typical range: 16–32.

### Training

- `--batch-size` — defaults to 1 for multimodal training (adjust based on VRAM).
- `--learning-rate` — typically 1e-4 to 5e-4 for LoRA fine-tuning.
- `--epochs` — usually 2–5; more data may allow fewer epochs.
- `--debug-first-batch` — prints token count, image tensor shape, and `image_grid_thw` for the first training example.

## Important Notes

- **GPU Required**: This fine-tuning requires a GPU with sufficient VRAM for the base model and image processing.
- **Image Formats**: Supported formats are PNG, JPG, JPEG, and WEBP. Images are converted to RGB.
- **Model Compatibility**: Use an image-text model. Text-only Qwen models will not accept frame inputs.
- **Scale**: `Qwen/Qwen3.6-35B-A3B` is much smaller than the 397B model, but local LoRA fine-tuning still needs substantial GPU memory or a supported distributed/quantized training stack.
- **Memory**: Image preprocessing increases memory usage. Adjust batch size if you encounter OOM errors.
- **Frame Count**: Lower `--fps` or `--max-frames` for longer videos if examples become too large for your model context or GPU memory.
- **Validation**: For production, add a validation dataset and monitor metrics during training.
