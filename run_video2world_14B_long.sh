#!/bin/bash
# Cosmos Predict 2.5 - Video2World Inference Script (14B Model - Long Videos)
# Autoregressive mode for videos longer than 77 frames

# Set your HuggingFace token
export HF_TOKEN="${HF_TOKEN:-your_hf_token_here}"

# Activate virtual environment
source .venv/bin/activate

# Parameters
INPUT="${1:-assets/base/robot_pouring.json}"
OUTPUT_DIR="${2:-outputs/video2world_14B_long}"
NUM_FRAMES="${3:-160}"  # 160 frames = ~10 seconds at 16fps
RESOLUTION="${4:-480,848}"
NUM_STEPS="${5:-35}"
GUIDANCE="${6:-7}"

echo "============================================"
echo "Cosmos Predict 2.5 - Video2World (14B Long)"
echo "============================================"
echo "Input: $INPUT"
echo "Output: $OUTPUT_DIR"
echo "Frames: $NUM_FRAMES"
echo "Resolution: $RESOLUTION"
echo "Steps: $NUM_STEPS"
echo "Guidance: $GUIDANCE"
echo "============================================"

python examples/inference.py \
  -i "$INPUT" \
  -o "$OUTPUT_DIR" \
  --model 14B/post-trained \
  --inference-type video2world \
  --num-steps "$NUM_STEPS" \
  --guidance "$GUIDANCE" \
  --resolution "$RESOLUTION" \
  --num-output-frames "$NUM_FRAMES" \
  --enable-autoregressive True \
  --chunk-size 77 \
  --chunk-overlap 8 \
  --offload-tokenizer \
  --offload-text-encoder \
  --offload-guardrail-models \
  --offload-diffusion-model

echo "============================================"
echo "Output saved to: $OUTPUT_DIR"
echo "============================================"
