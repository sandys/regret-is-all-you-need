FROM python:3.11-slim

# Install git for patch application
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Initialize git repo for patch application
RUN git init && git config user.email "test@test.com" && git config user.name "Test"

# Copy task files
COPY . /app/

# Commit initial state so git apply works
RUN git add -A && git commit -m "Initial commit"

# Simple HTTP server to serve HTML
# The agent's generated HTML will be placed at /app/index.html
CMD ["python", "-m", "http.server", "8000", "--bind", "0.0.0.0"]
