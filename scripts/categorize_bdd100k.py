#!/usr/bin/env python3
"""Categorize BDD100K videos into scenario buckets."""

import json
import os
from pathlib import Path
from collections import defaultdict

# Paths
LABELS_DIR = Path("/workspace/cosmos-predict/dataset/100k/train")
VIDEOS_DIR = Path("/workspace/cosmos-predict/dataset/bdd100k/videos/train")
OUTPUT_DIR = Path("/workspace/cosmos-predict/dataset/scenario_buckets")
OUTPUT_DIR.mkdir(exist_ok=True)

# Define 5 scenario buckets with matching criteria
BUCKETS = {
    "1_day_clear_low_traffic_urban": {
        "description": "Day / Clear / Low traffic / Urban",
        "weather": ["clear"],
        "timeofday": ["daytime"],
        "scene": ["city street", "residential"],
        "max_objects": 5,  # Low traffic = few objects
        "prompt": "A dashcam video of an autonomous vehicle driving through a quiet urban street during a clear sunny day. Light traffic with few vehicles around. Clear visibility, well-lit road, residential or commercial area.",
    },
    "2_day_clear_high_traffic_urban": {
        "description": "Day / Clear / High traffic / Urban",
        "weather": ["clear"],
        "timeofday": ["daytime"],
        "scene": ["city street"],
        "min_objects": 8,  # High traffic = many objects
        "prompt": "A dashcam video of an autonomous vehicle driving through a busy urban intersection during a clear sunny day. Heavy traffic with many vehicles and pedestrians. Clear visibility, crowded city street with traffic lights.",
    },
    "3_night_clear_mixed_traffic_urban": {
        "description": "Night / Clear / Mixed traffic / Urban",
        "weather": ["clear"],
        "timeofday": ["night"],
        "scene": ["city street", "residential"],
        "prompt": "A dashcam video of an autonomous vehicle driving through an urban street at night. Moderate traffic with headlights visible. Street lights illuminating the road, neon signs and building lights in the background.",
    },
    "4_day_rain_fog_mixed_traffic_urban": {
        "description": "Day / Rain or Fog / Mixed traffic / Urban",
        "weather": ["rainy", "foggy", "snowy", "overcast"],
        "timeofday": ["daytime", "dawn/dusk"],
        "scene": ["city street", "residential"],
        "prompt": "A dashcam video of an autonomous vehicle driving through an urban area during rainy or foggy weather. Wet road surface with reflections, reduced visibility. Vehicles have headlights on.",
    },
    "5_highway_day_clear_medium_traffic": {
        "description": "Highway / Day / Clear / Medium traffic",
        "weather": ["clear", "partly cloudy"],
        "timeofday": ["daytime"],
        "scene": ["highway"],
        "prompt": "A dashcam video of an autonomous vehicle driving on a highway during a clear sunny day. Medium traffic flow with vehicles in multiple lanes. Open road ahead, highway signs visible, guardrails on the sides.",
    },
}


def count_vehicles(frames):
    """Count max vehicles in any frame."""
    max_count = 0
    for frame in frames:
        count = sum(1 for obj in frame.get("objects", [])
                   if obj.get("category") in ["car", "truck", "bus", "motorcycle", "bicycle", "pedestrian"])
        max_count = max(max_count, count)
    return max_count


def match_bucket(attrs, frames, criteria):
    """Check if video attributes match bucket criteria."""
    weather = attrs.get("weather", "").lower()
    timeofday = attrs.get("timeofday", "").lower()
    scene = attrs.get("scene", "").lower()

    # Check weather
    if not any(w in weather for w in criteria["weather"]):
        return False

    # Check time of day
    if not any(t in timeofday for t in criteria["timeofday"]):
        return False

    # Check scene
    if not any(s in scene for s in criteria["scene"]):
        return False

    # Check traffic level if specified
    vehicle_count = count_vehicles(frames)
    if "max_objects" in criteria and vehicle_count > criteria["max_objects"]:
        return False
    if "min_objects" in criteria and vehicle_count < criteria["min_objects"]:
        return False

    return True


def main():
    print("=" * 60)
    print("BDD100K Video Categorization into Scenario Buckets")
    print("=" * 60)

    # Get list of available videos
    available_videos = set()
    if VIDEOS_DIR.exists():
        available_videos = {f.stem for f in VIDEOS_DIR.glob("*.mov")}
    print(f"\nAvailable videos: {len(available_videos)}")

    # Categorize videos
    bucket_videos = defaultdict(list)
    stats = defaultdict(lambda: defaultdict(int))

    label_files = list(LABELS_DIR.glob("*.json"))
    print(f"Label files: {len(label_files)}")

    for label_file in label_files:
        video_id = label_file.stem

        # Only process if video exists
        if video_id not in available_videos:
            continue

        try:
            with open(label_file) as f:
                data = json.load(f)

            attrs = data.get("attributes", {})
            frames = data.get("frames", [])

            # Track stats
            stats["weather"][attrs.get("weather", "unknown")] += 1
            stats["timeofday"][attrs.get("timeofday", "unknown")] += 1
            stats["scene"][attrs.get("scene", "unknown")] += 1

            # Match to buckets
            for bucket_name, criteria in BUCKETS.items():
                if match_bucket(attrs, frames, criteria):
                    vehicle_count = count_vehicles(frames)
                    bucket_videos[bucket_name].append({
                        "video_id": video_id,
                        "video_path": str(VIDEOS_DIR / f"{video_id}.mov"),
                        "weather": attrs.get("weather"),
                        "timeofday": attrs.get("timeofday"),
                        "scene": attrs.get("scene"),
                        "vehicle_count": vehicle_count,
                    })
                    break  # Each video goes to only one bucket

        except Exception as e:
            print(f"Error processing {label_file}: {e}")

    # Print stats
    print("\n" + "=" * 60)
    print("Dataset Statistics (available videos only)")
    print("=" * 60)
    for category, counts in stats.items():
        print(f"\n{category.upper()}:")
        for value, count in sorted(counts.items(), key=lambda x: -x[1]):
            print(f"  {value}: {count}")

    # Print bucket results
    print("\n" + "=" * 60)
    print("Scenario Bucket Results")
    print("=" * 60)

    all_buckets = {}
    for bucket_name, criteria in BUCKETS.items():
        videos = bucket_videos[bucket_name]
        print(f"\n{bucket_name}: {len(videos)} videos")
        print(f"  Description: {criteria['description']}")

        # Save bucket info
        bucket_info = {
            "name": bucket_name,
            "description": criteria["description"],
            "prompt": criteria["prompt"],
            "videos": videos[:10],  # First 10 for display
            "total_count": len(videos),
        }
        all_buckets[bucket_name] = bucket_info

        # Show first few videos
        for v in videos[:3]:
            print(f"    - {v['video_id']}: {v['weather']}/{v['timeofday']}/{v['scene']} ({v['vehicle_count']} vehicles)")

    # Save manifest
    manifest_path = OUTPUT_DIR / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(all_buckets, f, indent=2)
    print(f"\nManifest saved to: {manifest_path}")

    # Create simple list for inference
    print("\n" + "=" * 60)
    print("VIDEOS FOR INFERENCE (1 per bucket)")
    print("=" * 60)

    inference_list = []
    for bucket_name, criteria in BUCKETS.items():
        videos = bucket_videos[bucket_name]
        if videos:
            v = videos[0]
            inference_list.append({
                "bucket": bucket_name,
                "description": criteria["description"],
                "video_id": v["video_id"],
                "video_path": v["video_path"],
                "prompt": criteria["prompt"],
            })
            print(f"\n[{criteria['description']}]")
            print(f"  Video: {v['video_id']}.mov")
            print(f"  Path: {v['video_path']}")

    # Save inference list
    inference_path = OUTPUT_DIR / "inference_list.json"
    with open(inference_path, "w") as f:
        json.dump(inference_list, f, indent=2)
    print(f"\nInference list saved to: {inference_path}")

    return inference_list


if __name__ == "__main__":
    main()
