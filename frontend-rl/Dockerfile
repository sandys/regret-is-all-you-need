FROM python:3.10-slim

# Install system deps
RUN apt-get update && apt-get install -y \
    android-tools-adb \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies
COPY pyproject.toml .
RUN pip install .

# Copy code
COPY frontend_rl/ frontend_rl/

CMD ["tail", "-f", "/dev/null"]
