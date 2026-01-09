# Design2Code Ground Truth Evaluation Image
#
# This image contains the official Design2Code evaluation metrics from:
# https://github.com/NoviScl/Design2Code
#
# Usage:
#   docker run -v /path/to/data:/data design2code-eval \
#     --reference /data/reference.html \
#     --generated /data/generated.html \
#     --output /data/scores.json

FROM python:3.10-slim

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    wget \
    curl \
    chromium \
    chromium-driver \
    fonts-liberation \
    libnss3 \
    libxss1 \
    libasound2 \
    libatk-bridge2.0-0 \
    libgtk-3-0 \
    libgbm1 \
    && rm -rf /var/lib/apt/lists/*

# Set up working directory
WORKDIR /app

# Clone Design2Code repo (metrics only)
RUN git clone --depth 1 https://github.com/NoviScl/Design2Code.git /app/design2code

# Install PyTorch CPU version first (use latest compatible)
RUN pip install --no-cache-dir \
    torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install other Python dependencies
RUN pip install --no-cache-dir \
    transformers \
    pillow==10.2.0 \
    opencv-python-headless \
    open-clip-torch \
    scipy \
    scikit-learn \
    numpy==1.26.1 \
    tqdm \
    beautifulsoup4 \
    playwright \
    colormath \
    scikit-image

# Install Playwright browsers
RUN playwright install chromium
RUN playwright install-deps chromium

# Copy our evaluation wrapper
COPY evaluate.py /app/evaluate.py
COPY entrypoint.sh /app/entrypoint.sh

RUN chmod +x /app/entrypoint.sh

# Add Design2Code to Python path
ENV PYTHONPATH="/app/design2code:${PYTHONPATH}"

ENTRYPOINT ["/app/entrypoint.sh"]
