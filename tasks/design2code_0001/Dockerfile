FROM python:3.11-slim

WORKDIR /app

# Copy task files
COPY . /app/

# Simple HTTP server to serve HTML
# The agent's generated HTML will be placed at /app/index.html
CMD ["python", "-m", "http.server", "8000", "--bind", "0.0.0.0"]
