# Cosmos Predict 2.5 - Scenario Bucketing for Video2World

This repository contains scripts and configurations for running NVIDIA Cosmos Predict 2.5 video2world inference on autonomous driving scenarios from the BDD100K dataset.

## Hardware Requirements

- **GPU**: NVIDIA H100 80GB HBM3 (tested)
- **CUDA**: 13.0+
- **Storage**: ~150GB for models + dataset

## Setup

### 1. Clone Cosmos Predict Repository

```bash
git clone https://github.com/nvidia/Cosmos-Predict.git cosmos-predict
cd cosmos-predict
```

### 2. Create Virtual Environment & Install Dependencies

```bash
uv venv .venv --python 3.10
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### 3. Set HuggingFace Token

```bash
export HF_TOKEN="your_hf_token_here"
```

### 4. Download BDD100K Dataset

Download from http://128.32.162.150/bdd100k/video_parts/ or the official BDD100K portal:
- `bdd100k_videos_train_00.zip` (18GB) - Contains 1000 video clips
- `bdd100k_labels.zip` (181MB) - Contains video attributes (weather, scene, time of day)

Extract to `dataset/bdd100k/`

## Scenario Buckets

The following 5 driving scenarios are supported:

| Bucket | Description | Sample Count |
|--------|-------------|--------------|
| 1 | Day / Clear / Low traffic / Urban | 14 videos |
| 2 | Day / Clear / High traffic / Urban | 36 videos |
| 3 | Night / Clear / Mixed traffic / Urban | 130 videos |
| 4 | Day / Rain or Fog / Mixed traffic / Urban | 72 videos |
| 5 | Highway / Day / Clear / Medium traffic | 46 videos |

## Usage

### Step 1: Categorize BDD100K Videos

```bash
cd dataset
python categorize_bdd100k.py
```

This creates `scenario_buckets/manifest.json` with categorized videos.

### Step 2: Prepare Inference Inputs

```bash
python prepare_bucket_inference.py
```

This extracts 2-second clips and resizes to 848x480 for each scenario.

### Step 3: Run Inference

**2B Model (Fast, ~1 min per video):**
```bash
./run_video2world.sh dataset/inference_inputs/1_day_clear_low_traffic_urban/1_day_clear_low_traffic_urban.json outputs/bucket1_2B
```

**14B Model (High Quality, ~4.5 min per video):**
```bash
./run_video2world_14B.sh dataset/inference_inputs/1_day_clear_low_traffic_urban/1_day_clear_low_traffic_urban.json outputs/bucket1_14B
```

**14B Model with Autoregressive (Long Videos):**
```bash
./run_video2world_14B_long.sh dataset/inference_inputs/1_day_clear_low_traffic_urban/1_day_clear_low_traffic_urban.json outputs/bucket1_14B_long 160
```

## Model Comparison

| Model | Inference Time | Output Frames | Resolution | Quality |
|-------|---------------|---------------|------------|---------|
| 2B | ~1 min | 77 frames (~5s) | 480x848 | Good |
| 14B | ~4.5 min | 77 frames (~5s) | 480x848 | Better |
| 14B + Autoregressive | ~13 min | 160 frames (~10s) | 480x848 | Best |

## Memory Optimization (H100 80GB)

All scripts use these offloading flags to fit in 80GB:
- `--offload-tokenizer` - Move tokenizer to CPU when not in use
- `--offload-text-encoder` - Move text encoder to CPU
- `--offload-guardrail-models` - Move safety models to CPU
- `--offload-diffusion-model` - (14B only) Move diffusion model to CPU between steps

## Resolution Support

### 480p (848x480) - Fully Supported
- Works on single H100 80GB with all offloading flags
- Recommended for single-GPU setups

### 720p (1280x720) - NOT Supported on Single H100

**Why 720p fails on H100 80GB:**

The VAE (Video Autoencoder) encoding step at 720p requires ~71GB of GPU memory for intermediate tensors during the 3D convolution forward pass. This is a fundamental limitation of the model architecture, not a software issue.

| Component | Memory Usage |
|-----------|-------------|
| VAE Encoder | ~3 GB (weights) |
| VAE Encoding Intermediate Tensors (720p) | ~71 GB (peak) |
| **Total for encoding alone** | **~74 GB** |

Even with the diffusion model fully offloaded to CPU, the VAE encoding step alone exceeds available memory due to:
1. Large 3D convolution intermediate activations
2. Memory fragmentation during tensor allocation
3. CUDA memory management overhead

**Solutions for 720p:**

1. **Multi-GPU with Context Parallelism** (Recommended)
   ```bash
   torchrun --nproc_per_node=2 examples/inference.py \
     --context-parallel-size 2 \
     --resolution "720,1280" \
     ...
   ```

2. **Use Higher-Memory GPUs**
   - H200 (141GB) - Should work
   - A100 80GB - Same limitation as H100
   - Multi-GPU setup recommended

3. **Future: Tiled VAE Encoding**
   - Not currently supported in Cosmos Predict 2.5
   - Would process video in spatial tiles to reduce peak memory

See [docs/720p_memory_analysis.md](docs/720p_memory_analysis.md) for detailed technical analysis.

## Files

```
├── README.md                        # This file
├── scripts/
│   ├── categorize_bdd100k.py        # Categorize videos into scenario buckets
│   ├── prepare_bucket_inference.py  # Prepare inference inputs
│   └── resize_inputs.py             # Resize videos to 848x480
├── run_video2world.sh               # 2B model inference
├── run_video2world_14B.sh           # 14B model inference
├── run_video2world_14B_long.sh      # 14B autoregressive long video
└── dataset/
    └── scenario_buckets/
        ├── manifest.json            # All categorized videos
        └── inference_list.json      # Videos selected for inference
```

## License

This project uses:
- NVIDIA Cosmos Predict 2.5 (NVIDIA AI Foundation Model License)
- BDD100K Dataset (BSD 3-Clause License)
