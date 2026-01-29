#!/bin/bash
# Cosmos Predict 2.5 - Video2World Inference Script
# Optimized for NVIDIA H100 80GB

# Set your HuggingFace token
export HF_TOKEN="${HF_TOKEN:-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}"

# Activate virtual environment
source .venv/bin/activate

# Default parameters (highest quality for H100 80GB)
INPUT="${1:-assets/base/robot_pouring.json}"
OUTPUT_DIR="${2:-outputs/video2world}"
RESOLUTION="${3:-576,1024}"  # Max resolution for H100 80GB: 576x1024
NUM_STEPS="${4:-35}"         # Higher = better quality (35 is good balance)
GUIDANCE="${5:-7}"           # 0-7, higher = follows prompt more closely

echo "============================================"
echo "Cosmos Predict 2.5 - Video2World Generation"
echo "============================================"
echo "Input: $INPUT"
echo "Output: $OUTPUT_DIR"
echo "Resolution: $RESOLUTION"
echo "Steps: $NUM_STEPS"
echo "Guidance: $GUIDANCE"
echo "============================================"

python examples/inference.py \
  -i "$INPUT" \
  -o "$OUTPUT_DIR" \
  --model 2B/post-trained \
  --inference-type video2world \
  --num-steps "$NUM_STEPS" \
  --guidance "$GUIDANCE" \
  --resolution "$RESOLUTION" \
  --offload-tokenizer \
  --offload-text-encoder \
  --offload-guardrail-models

echo "============================================"
echo "Output saved to: $OUTPUT_DIR"
echo "============================================"
