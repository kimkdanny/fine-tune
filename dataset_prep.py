import argparse
import base64
import json
from pathlib import Path
from io import BytesIO
import cv2
from PIL import Image


def extract_frames_from_video(video_path: Path, fps: float = 1.0, max_frames: int = 128) -> list[Image.Image]:
    """Extract frames from MP4 video file at specified FPS."""
    if fps <= 0:
        raise ValueError(f"FPS must be greater than 0, got {fps}")

    cap = cv2.VideoCapture(str(video_path))
    frames = []
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    
    # Get video properties
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, int(video_fps / fps)) if fps > 0 and video_fps > 0 else 1
    
    print(f"Video: {video_fps} FPS, {total_frames} total frames, extracting every {frame_interval} frames")
    
    frame_count = 0
    extracted_count = 0
    
    while cap.isOpened() and extracted_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_interval == 0:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Convert to PIL Image
            pil_image = Image.fromarray(frame_rgb)
            frames.append(pil_image)
            extracted_count += 1
        
        frame_count += 1
    
    cap.release()
    print(f"Extracted {extracted_count} frames from {video_path.name}")
    return frames


def encode_image_to_base64(image: Image.Image) -> str:
    """Encode PIL Image to base64 string."""
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=90, optimize=True)
    buffer.seek(0)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def build_training(video_path: Path, label: int, fps: float = 1.0, max_frames: int = 128) -> dict:
    """Build a training record from a video file."""
    frames = extract_frames_from_video(video_path, fps, max_frames)
    
    if not frames:
        raise ValueError(f"No frames extracted from {video_path}")

    # Encode all frames as base64
    image_data = [encode_image_to_base64(frame) for frame in frames]
    
    prompt = (
        f"I have {len(frames)} video frames.\n"
        'Question: Does any frame appear AI-generated? Answer only "yes" or "no".'
    )
    label_text = "yes" if label == 1 else "no"
    
    return {
        "prompt": prompt,
        "label": label_text,
        "images": image_data,
        "num_frames": len(frames),
        "video_path": str(video_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a dataset for Qwen image-frame classification from MP4 videos.")
    parser.add_argument("--ai-videos", type=Path, default=Path("/Users/dannykim/aibenchmark/ai_videos"), help="Directory containing AI-generated video files.")
    parser.add_argument("--real-videos", type=Path, default=Path("/Users/dannykim/aibenchmark/real_videos"), help="Directory containing real video files.")
    parser.add_argument("--output-file", type=Path, required=True, help="Output dataset file path (JSONL).")
    parser.add_argument("--fps", type=float, default=1.0, help="Frames per second to extract from videos (default: 1.0).")
    parser.add_argument("--max-frames", type=int, default=128, help="Maximum sampled frames to extract per video.")
    args = parser.parse_args()

    if args.fps <= 0:
        raise ValueError(f"--fps must be greater than 0, got {args.fps}")
    if args.max_frames <= 0:
        raise ValueError(f"--max-frames must be greater than 0, got {args.max_frames}")

    if not args.ai_videos.exists() or not args.real_videos.exists():
        raise FileNotFoundError("AI videos or real videos directory not found.")

    examples = []
    
    # Process AI-generated videos (positive examples)
    ai_videos = sorted(p for p in args.ai_videos.iterdir() if p.is_file() and p.suffix.lower() == '.mp4')
    print(f"Found {len(ai_videos)} AI-generated videos")
    for video_path in ai_videos:
        try:
            examples.append(build_training(video_path, 1, args.fps, args.max_frames))
        except Exception as e:
            print(f"Warning: Failed to process {video_path}: {e}")
            continue
    
    # Process real videos (negative examples)
    real_videos = sorted(p for p in args.real_videos.iterdir() if p.is_file() and p.suffix.lower() == '.mp4')
    print(f"Found {len(real_videos)} real videos")
    for video_path in real_videos:
        try:
            examples.append(build_training(video_path, 0, args.fps, args.max_frames))
        except Exception as e:
            print(f"Warning: Failed to process {video_path}: {e}")
            continue

    with args.output_file.open("w", encoding="utf-8") as out_file:
        for example in examples:
            out_file.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"Wrote {len(examples)} examples to {args.output_file}")


if __name__ == "__main__":
    main()
