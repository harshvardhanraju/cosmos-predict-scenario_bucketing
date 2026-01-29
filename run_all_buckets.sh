#!/bin/bash
# Run video2world inference on all 5 scenario buckets
# Usage: ./run_all_buckets.sh [model] [output_base]
# model: 2B or 14B (default: 2B)
# output_base: output directory prefix (default: outputs)

MODEL="${1:-2B}"
OUTPUT_BASE="${2:-outputs}"

export HF_TOKEN="${HF_TOKEN:-your_hf_token_here}"
source .venv/bin/activate

BUCKETS=(
    "1_day_clear_low_traffic_urban"
    "2_day_clear_high_traffic_urban"
    "3_night_clear_mixed_traffic_urban"
    "4_day_rain_fog_mixed_traffic_urban"
    "5_highway_day_clear_medium_traffic"
)

echo "============================================"
echo "Running Video2World on All 5 Scenario Buckets"
echo "Model: $MODEL"
echo "Output: $OUTPUT_BASE"
echo "============================================"

for bucket in "${BUCKETS[@]}"; do
    echo ""
    echo "Processing: $bucket"
    echo "----------------------------------------"

    INPUT="dataset/inference_inputs/${bucket}/${bucket}.json"
    OUTPUT="${OUTPUT_BASE}/bdd100k_${bucket}_${MODEL}"

    if [ "$MODEL" == "14B" ]; then
        python examples/inference.py \
            -i "$INPUT" \
            -o "$OUTPUT" \
            --model 14B/post-trained \
            --inference-type video2world \
            --num-steps 35 \
            --guidance 7 \
            --resolution "480,848" \
            --offload-tokenizer \
            --offload-text-encoder \
            --offload-guardrail-models \
            --offload-diffusion-model
    else
        python examples/inference.py \
            -i "$INPUT" \
            -o "$OUTPUT" \
            --model 2B/post-trained \
            --inference-type video2world \
            --num-steps 35 \
            --guidance 7 \
            --resolution "480,848" \
            --offload-tokenizer \
            --offload-text-encoder \
            --offload-guardrail-models
    fi

    echo "Completed: $bucket"
done

echo ""
echo "============================================"
echo "All buckets processed!"
echo "Outputs saved to: $OUTPUT_BASE/bdd100k_*"
echo "============================================"
