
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

WORKDIR /testbed

# Try shallow clone first, fall back to full clone if commit is orphaned
RUN git init && \
    git remote add origin https://github.com/django/django && \
    (git fetch --depth 1 origin e7fd69d051eaa67cb17f172a39b57253e9cb831a && git checkout FETCH_HEAD) || \
    (echo "Shallow clone failed, doing full clone..." && \
     git fetch origin && git checkout e7fd69d051eaa67cb17f172a39b57253e9cb831a)

# Upgrade pip
RUN pip install --upgrade pip setuptools wheel

# Install Django and dependencies
RUN pip install -e '.[argon2]' && pip install tblib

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
