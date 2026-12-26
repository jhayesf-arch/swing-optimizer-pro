#!/bin/sh
# Copy the hip-from-video code to the website. Run after changing it in backend/.
cd "$(dirname "$0")/.." && cp backend/signals.py backend/hip_video.py backend/hip_video_model.npz docs/hip/
