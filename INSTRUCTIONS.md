# Real-Time Sports Tracking (YOLOv10 + ByteTrack)
**CSSE 461 Final Project Code Deliverable**

This repository contains the custom integration script (`main_tracking.py`) required to run real-time multi-object tracking. It bridges **YOLOv10** (for spatial detection) with **ByteTrack** (for temporal association).

## 1. Prerequisites
This code was tested on a Linux GPU environment using Anaconda.
Please ensure you have `git`, `conda`, and `wget` installed.

## 2. Environment Setup
Run the following commands in your terminal to create the environment and install dependencies:

```bash
# Create and activate a clean Python 3.9 environment
conda create -n cv_tracking python=3.9 -y
conda activate cv_tracking

# Install PyTorch (Update the CUDA version depending on your hardware)
pip install torch torchvision torchaudio

# Install required helper libraries
pip install opencv-python-headless numpy loguru lap cython_bbox