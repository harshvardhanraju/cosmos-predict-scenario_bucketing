#!/usr/bin/env python3
"""Resize video inputs to 848x480 for video2world inference."""

import subprocess
from pathlib import Path

INPUT_DIR = Path("/workspace/cosmos-predict/dataset/inference_inputs")
TARGET_WIDTH = 848
TARGET_HEIGHT = 480

def resize_video(input_path, output_path):
    """Resize video to target resolution."""
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-vf", f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease,pad={TARGET_WIDTH}:{TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-an",
        str(output_path)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0


def main():
    print("Resizing videos to 848x480...")

    for bucket_dir in INPUT_DIR.iterdir():
        if not bucket_dir.is_dir():
            continue

        for video in bucket_dir.glob("*.mp4"):
            backup = video.with_suffix(".mp4.bak")

            # Backup original
            video.rename(backup)

            # Resize
            print(f"  Resizing {video.name}...")
            if resize_video(backup, video):
                # Check new size
                result = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "v:0",
                     "-show_entries", "stream=width,height", "-of", "csv=p=0",
                     str(video)],
                    capture_output=True, text=True
                )
                print(f"    New resolution: {result.stdout.strip()}")
                backup.unlink()  # Remove backup
            else:
                # Restore backup on failure
                backup.rename(video)
                print(f"    ERROR: Failed to resize")

    print("Done!")


if __name__ == "__main__":
    main()
