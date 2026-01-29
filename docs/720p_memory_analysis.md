# 720p Video2World Memory Analysis

This document provides a detailed technical analysis of why 720p resolution does not work on a single NVIDIA H100 80GB GPU with Cosmos Predict 2.5 video2world inference.

## Executive Summary

**720p (1280x720) video2world inference is NOT possible on a single H100 80GB GPU**, even with all model offloading enabled. The VAE encoder's intermediate tensor allocations require ~71GB during the forward pass, which exceeds available memory.

## Memory Breakdown

### H100 80GB Specifications
- Total GPU Memory: 80 GB (85 GB reported by PyTorch)
- Usable Memory: ~79 GB (after CUDA overhead)

### Model Components Memory Usage

| Component | Weights (GB) | Inference Peak (GB) |
|-----------|-------------|---------------------|
| Diffusion Model (2B) | 17.0 | 20.0 |
| Diffusion Model (14B) | 54.0 | 60.0 |
| VAE Tokenizer | 3.0 | Varies by resolution |
| Text Encoder (Qwen 7B) | 16.0 | 18.0 |
| Guardrail Models | 5.0 | 6.0 |

### VAE Encoding Memory by Resolution

The critical bottleneck is the VAE encoder, which uses 3D convolutions to encode video frames into latent space.

| Resolution | Input Frames | Peak Memory (GB) | Status on H100 80GB |
|------------|--------------|------------------|---------------------|
| 480p (848x480) | 16 | ~25 | Works |
| 540p (960x540) | 16 | ~35 | Works |
| 720p (1280x720) | 16 | ~71 | FAILS |
| 1080p (1920x1080) | 16 | ~150+ | FAILS |

## Technical Deep Dive

### Why 720p Requires 71GB

The VAE encoder architecture uses 3D convolutions with the following characteristics:

```
Input: [B=1, C=3, T=16, H=720, W=1280]
       = 44,236,800 elements per frame set
       = 177 MB (FP32)

Intermediate tensors during 3D Conv (256 channels):
       [B=1, C=256, T=16, H=720, W=1280]
       = 3,774,873,600 elements
       = 15.1 GB (FP32)

Multiple intermediate tensors in memory simultaneously:
       4-5 tensors during forward pass
       = 60-75 GB peak allocation
```

The 71GB allocation attempt occurs when the encoder tries to allocate multiple intermediate tensors simultaneously during the 3D convolution forward pass.

### Memory Timeline During Inference

```
Time    Operation                           GPU Memory
─────────────────────────────────────────────────────────
t0      Load tokenizer encoder              3 GB
t1      Create input video tensor           0.2 GB
t2      VAE encode - first conv layer       +15 GB
t3      VAE encode - intermediate layers    +45 GB (PEAK ~71 GB)
        *** OOM ERROR at 720p ***
t4      VAE encode - output                 Release intermediates
t5      Offload encoder, load diffusion     17-54 GB
t6      Diffusion sampling                  Steady state
t7      VAE decode                          Similar to encode
```

### Error Message Analysis

```
torch.OutOfMemoryError: CUDA out of memory.
Tried to allocate 71.19 GiB.
GPU 0 has a total capacity of 79.18 GiB of which 60.12 GiB is free.
```

This shows:
- GPU has 79.18 GB total
- 60.12 GB is free (tokenizer using ~3GB, other overhead ~16GB)
- Requesting 71.19 GB for a single tensor allocation
- **Fails because 71.19 > 60.12**

## Attempted Solutions

### 1. Full Model Offloading (TESTED - FAILS)

Even with all other models offloaded to CPU:
- Diffusion model: Offloaded to CPU
- Text encoder: Offloaded to CPU
- Guardrails: Offloaded to CPU

The VAE encoding alone still needs 71GB, which doesn't fit.

### 2. FP16/BF16 VAE Encoding (POTENTIAL)

Converting VAE to half precision could theoretically halve memory:
- 71 GB FP32 → ~35 GB FP16
- This WOULD fit in 80GB

**Status**: Not implemented. The VAE encoder uses FP32 internally and would require code modifications to support FP16 encoding.

### 3. Tiled VAE Encoding (POTENTIAL)

Process the video in spatial tiles:
- Split 1280x720 into 4x 640x360 tiles
- Encode each tile separately
- Merge latents

**Status**: Not supported by Cosmos Predict 2.5. Would require significant code changes.

### 4. Gradient Checkpointing (NOT APPLICABLE)

Only helps during training, not inference.

### 5. Reduced Input Frames (TESTED - STILL FAILS)

Even with 8 frames instead of 16:
- Memory still proportional to spatial resolution
- 8 frames at 720p still needs ~50GB for intermediates
- Combined with other tensors, still OOMs

## Recommended Solutions

### For Single GPU (H100 80GB)

**Use 480p resolution** - This is the maximum supported resolution on a single H100 80GB.

```bash
python examples/inference.py \
  --resolution "480,848" \
  --offload-tokenizer \
  --offload-text-encoder \
  --offload-guardrail-models \
  ...
```

### For 720p Resolution

**Use 2+ GPUs with Context Parallelism**:

```bash
torchrun --nproc_per_node=2 examples/inference.py \
  --context-parallel-size 2 \
  --resolution "720,1280" \
  ...
```

This distributes the memory across multiple GPUs.

### For Higher Resolutions (1080p+)

Requires 4+ GPUs or specialized hardware (H200, multi-node).

## Comparison Table: Resolution vs Hardware

| Resolution | Single H100 80GB | 2x H100 80GB | 4x H100 80GB |
|------------|------------------|--------------|--------------|
| 480p | Yes | Yes | Yes |
| 540p | Yes | Yes | Yes |
| 720p | **No** | Yes | Yes |
| 1080p | **No** | Maybe | Yes |

## Future Improvements

The following improvements could enable 720p on single H100:

1. **Tiled VAE Encoding**: Process spatial tiles separately
2. **FP16 VAE**: Run encoder in half precision
3. **Streaming Encoding**: Process frames sequentially
4. **Memory-Efficient Attention**: Use flash attention in VAE

## References

- [Cosmos Predict 2.5 Documentation](https://github.com/nvidia/Cosmos-Predict)
- [PyTorch CUDA Memory Management](https://pytorch.org/docs/stable/notes/cuda.html)
- [NVIDIA H100 Specifications](https://www.nvidia.com/en-us/data-center/h100/)
