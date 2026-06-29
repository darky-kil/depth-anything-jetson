# Depth Anything V2 on Jetson Orin Nano

Real-time monocular depth estimation on edge hardware using Meta's Depth Anything V2 + NVIDIA TensorRT FP16.

![demo](assets/demo.gif)

<img width="728" height="406" alt="image" src="https://github.com/user-attachments/assets/a2d163fa-7d3b-4296-8f94-2549ceea9928" />

## What it does
Takes a standard webcam feed and outputs a live depth map — estimating how far each pixel is from the camera using a single monocular camera. No stereo camera, no LiDAR, no RealSense needed.

## Why it matters
Built during a research internship developing an autonomous USV (Unmanned Surface Vehicle). The goal: replace a $300 Intel RealSense D435 depth camera with a $30 webcam + edge AI inference on a Jetson Orin Nano.

## Benchmark — Jetson Orin Nano (8 SM Ampere GPU, 8GB unified memory)

| Mode | FPS | Latency |
|---|---|---|
| ONNX Runtime (CPU only) | 0.8 FPS | ~1250 ms |
| TensorRT FP16 (GPU) | **34 FPS** | ~29 ms |
| Live webcam pipeline | ~12 FPS | — |

**42x speedup** from CPU baseline to TensorRT FP16.

## Stack
- Jetson Orin Nano — JetPack 6 (R36.4.3), CUDA 12.6, TensorRT 10.3
- Depth Anything V2 ViT-S (Meta, 2024)
- ONNX Runtime + pycuda + OpenCV

## Setup
```bash
pip3 install pycuda huggingface_hub onnxruntime opencv-python-headless

# download model
python3 -c "
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='onnx-community/depth-anything-v2-small', filename='onnx/model.onnx', local_dir='.')
"

# build TRT engine (takes ~30 mins, one-time)
bash build_engine.sh

# run
python3 inference.py
```

## How it works
1. Webcam frame → resize to 518×518, normalize to [0,1]
2. Copy to GPU VRAM via pycuda
3. TensorRT FP16 engine runs inference (~29ms pure GPU)
4. Copy depth map back to CPU
5. Apply INFERNO colormap, display side-by-side with RGB

The `.engine` file is compiled specifically for the Orin Nano's Ampere architecture — it won't run on other hardware, which is intentional. TensorRT optimizes every layer for the exact GPU it's built on.
