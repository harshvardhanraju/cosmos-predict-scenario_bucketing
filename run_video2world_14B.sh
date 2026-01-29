#!/bin/bash
# Cosmos Predict 2.5 - Video2World Inference Script (14B Model)
# Optimized for NVIDIA H100 80GB - Highest Quality

# Set your HuggingFace token
export HF_TOKEN="${HF_TOKEN:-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}"

# Activate virtual environment
source .venv/bin/activate

# Default parameters (highest quality for H100 80GB with 14B model)
INPUT="${1:-assets/base/robot_pouring.json}"
OUTPUT_DIR="${2:-outputs/video2world_14B}"
RESOLUTION="${3:-480,848}"  # Max resolution for 14B on H100 80GB
NUM_STEPS="${4:-35}"        # Higher = better quality
GUIDANCE="${5:-7}"          # 0-7, higher = follows prompt more closely

echo "============================================"
echo "Cosmos Predict 2.5 - Video2World (14B Model)"
echo "============================================"
echo "Input: $INPUT"
echo "Output: $OUTPUT_DIR"
echo "Resolution: $RESOLUTION"
echo "Steps: $NUM_STEPS"
echo "Guidance: $GUIDANCE"
echo "Note: 14B takes ~4x longer than 2B but produces higher quality"
echo "============================================"

python examples/inference.py \
  -i "$INPUT" \
  -o "$OUTPUT_DIR" \
  --model 14B/post-trained \
  --inference-type video2world \
  --num-steps "$NUM_STEPS" \
  --guidance "$GUIDANCE" \
  --resolution "$RESOLUTION" \
  --offload-tokenizer \
  --offload-text-encoder \
  --offload-guardrail-models \
  --offload-diffusion-model

echo "============================================"
echo "Output saved to: $OUTPUT_DIR"
echo "============================================"
