# syntax=docker/dockerfile:1.7
FROM python:3.11-slim

# Install git, patch, and system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    patch \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv for faster package installation
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /testbed

# Try shallow clone first, fall back to full clone if commit is orphaned
RUN git init && \
    git remote add origin https://github.com/sphinx-doc/sphinx && \
    (git fetch --depth 1 origin e05cef574b8f23ab1b57f57e7da6dee509a4e230 && git checkout FETCH_HEAD) || \
    (echo "Shallow clone failed, doing full clone..." && \
     git fetch origin && git checkout e05cef574b8f23ab1b57f57e7da6dee509a4e230)

# Install sphinx and dependencies using uv (faster than pip)
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -e '.[test]'

# Create output directory for docs
RUN mkdir -p /tmp/sphinx_output

# Build sample docs (if doc/ exists)
RUN cd doc && make html BUILDDIR=/tmp/sphinx_output 2>/dev/null || \
    cd docs && make html BUILDDIR=/tmp/sphinx_output 2>/dev/null || \
    sphinx-build -b html . /tmp/sphinx_output 2>/dev/null || \
    echo "No docs to build"

# Expose the server port
EXPOSE 8000

# Serve the docs
CMD ["python", "-m", "http.server", "8000", "--directory", "/tmp/sphinx_output/html"]
