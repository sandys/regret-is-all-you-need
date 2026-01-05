# Per-Task Dockerfiles

This directory contains per-task Dockerfiles for SWE-RL tasks that need customized build configurations.

## Directory Structure

```
tasks/
├── carbon-design-system__carbon-10283/
│   └── Dockerfile          # Complete, self-contained
├── PrismJS__prism-1585/
│   └── Dockerfile
└── ...
```

## Creating a Task Dockerfile

Use the CLI to scaffold a new Dockerfile from SWE-bench metadata:

```bash
python -m swe_rl.cli init-task carbon-design-system__carbon-10283
```

This creates `tasks/carbon-design-system__carbon-10283/Dockerfile` with defaults from SWE-bench.

## How It Works

1. When building a task image, `docker_builder.py` checks for `tasks/{instance_id}/Dockerfile`
2. If found → build from that Dockerfile directly
3. If not found → fall back to template-based generation

## Example Dockerfile

```dockerfile
# Dockerfile for carbon-design-system__carbon-10283
FROM node:16

RUN apt-get update && apt-get install -y git curl ca-certificates patch \
    && rm -rf /var/lib/apt/lists/* \
    && corepack enable

# Environment variables for older dependencies
ENV NODE_OPTIONS="--openssl-legacy-provider"
ENV CI=true

WORKDIR /testbed

# Clone at specific commit
RUN git init && \
    git remote add origin https://github.com/carbon-design-system/carbon && \
    git fetch --depth 1 origin abc123 && git checkout FETCH_HEAD

# Remove stale lockfile
RUN rm -rf yarn.lock

# Install with relaxed settings
RUN yarn install --ignore-engines --ignore-optional || yarn install --ignore-scripts

RUN npm install -g serve

EXPOSE 3000
CMD ["yarn", "storybook", "--port", "3000", "--ci"]
```

## Testing a Dockerfile

```bash
# Build locally
docker build -t test-task tasks/carbon-design-system__carbon-10283/

# Run and verify
docker run -p 3000:3000 test-task
```

## Listing Configured Tasks

```bash
python -m swe_rl.cli list-configs
```

## Environment Variable

The tasks directory location can be configured via:

```bash
export SWE_RL_TASKS_DIR=/path/to/tasks
```

Defaults to `./tasks/` relative to the project root.
