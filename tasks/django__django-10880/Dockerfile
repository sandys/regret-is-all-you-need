# syntax=docker/dockerfile:1.7
FROM python:3.11-slim

# Install git, patch, and system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    patch \
    build-essential \
    libpq-dev \
    libffi-dev \
    libssl-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Install uv for faster package installation
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /testbed

# Try shallow clone first, fall back to full clone if commit is orphaned
RUN git init && \
    git remote add origin https://github.com/django/django && \
    (git fetch --depth 1 origin 838e432e3e5519c5383d12018e6c78f8ec7833c1 && git checkout FETCH_HEAD) || \
    (echo "Shallow clone failed, doing full clone..." && \
     git fetch origin && git checkout 838e432e3e5519c5383d12018e6c78f8ec7833c1)

# Install Django and dependencies using uv (faster than pip)
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -e '.[argon2]' tblib

# Create a minimal test project for visual testing
RUN mkdir -p /testproject
WORKDIR /testproject

# Create Django test project
RUN django-admin startproject testsite . || true

# Configure Django settings for testing
RUN echo "ALLOWED_HOSTS = ['*']" >> testsite/settings.py || true
RUN echo "DEBUG = True" >> testsite/settings.py || true

# Create initial database
RUN python manage.py migrate --run-syncdb 2>/dev/null || true

# Create superuser for admin access
RUN echo "from django.contrib.auth import get_user_model; User = get_user_model(); User.objects.create_superuser('admin', 'admin@test.com', 'admin')" | python manage.py shell 2>/dev/null || true

# Expose the server port
EXPOSE 8000

# Run Django development server
CMD ["python", "manage.py", "runserver", "0.0.0.0:8000"]
