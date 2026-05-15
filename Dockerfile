# ── Stage 1: base ──────────────────────────────────────────────────────────────
FROM python:3.11-slim AS base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FISH_MODEL_PATH=/app/nn/fish_model_advanced.h5 \
    DISEASE_MODEL_PATH=/app/model/fish_disease_classifier_resnet50.h5 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    libgl1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first (much smaller than GPU version)
RUN pip install torch==2.3.1+cpu torchvision==0.18.1+cpu \
    --extra-index-url https://download.pytorch.org/whl/cpu

# Install TensorFlow and remaining requirements
RUN pip install flask==3.0.3 Pillow==10.3.0 numpy==1.26.4 h5py==3.11.0 \
    gunicorn==22.0.0 tensorflow-cpu==2.16.1 pymongo==4.7.2 flask-login==0.6.3 \
    bcrypt==4.1.3 google-genai

# Copy application files
COPY app.py .
COPY templates/ templates/
COPY static/ static/

# Copy both models
COPY nn/fish_model_advanced.h5 nn/fish_model_advanced.h5
COPY model/ model/

# Expose port
EXPOSE 5000

# Run with gunicorn for production
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--timeout", "120", "app:app"]
