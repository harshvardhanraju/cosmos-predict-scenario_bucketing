#!/usr/bin/env python3
"""Prepare video2world inference inputs from BDD100K scenario buckets."""

import json
import subprocess
import shutil
from pathlib import Path

# Paths
INFERENCE_LIST = Path("/workspace/cosmos-predict/dataset/scenario_buckets/inference_list.json")
OUTPUT_DIR = Path("/workspace/cosmos-predict/dataset/inference_inputs")
OUTPUT_DIR.mkdir(exist_ok=True)

def extract_video_segment(input_path, output_path, start_sec=5, duration_sec=2):
    """Extract a segment from the video and convert to mp4."""
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start_sec),
        "-i", str(input_path),
        "-t", str(duration_sec),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-an",  # No audio
        str(output_path)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"FFmpeg error: {result.stderr}")
        return False
    return True


def main():
    print("=" * 60)
    print("Preparing Video2World Inference Inputs")
    print("=" * 60)

    with open(INFERENCE_LIST) as f:
        inference_list = json.load(f)

    prepared = []
    for item in inference_list:
        bucket = item["bucket"]
        video_path = Path(item["video_path"])

        print(f"\n[{item['description']}]")
        print(f"  Source: {video_path.name}")

        if not video_path.exists():
            print(f"  ERROR: Video not found!")
            continue

        # Create bucket directory
        bucket_dir = OUTPUT_DIR / bucket
        bucket_dir.mkdir(exist_ok=True)

        # Extract video segment (2 seconds from middle of clip)
        output_video = bucket_dir / f"{bucket}.mp4"
        print(f"  Extracting segment...")

        if extract_video_segment(video_path, output_video):
            # Create inference JSON
            json_path = bucket_dir / f"{bucket}.json"
            inference_data = {
                "inference_type": "video2world",
                "name": bucket,
                "input_path": output_video.name,
                "prompt": item["prompt"],
            }
            with open(json_path, "w") as f:
                json.dump(inference_data, f, indent=2)

            print(f"  Output: {output_video}")
            print(f"  JSON: {json_path}")

            prepared.append({
                "bucket": bucket,
                "description": item["description"],
                "video_path": str(output_video),
                "json_path": str(json_path),
                "prompt": item["prompt"],
            })
        else:
            print(f"  ERROR: Failed to extract video segment")

    # Save prepared list
    prepared_path = OUTPUT_DIR / "prepared_inputs.json"
    with open(prepared_path, "w") as f:
        json.dump(prepared, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Prepared {len(prepared)} inference inputs")
    print(f"Saved to: {prepared_path}")
    print("=" * 60)

    # Print commands for inference
    print("\nInference commands:")
    for p in prepared:
        print(f"\n# {p['description']}")
        print(f"python examples/inference.py -i {p['json_path']} -o outputs/bdd100k_{p['bucket']} --model 2B/post-trained --inference-type video2world")

    return prepared


if __name__ == "__main__":
    main()
