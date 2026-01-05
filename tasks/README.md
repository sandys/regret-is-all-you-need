# Per-Task Dockerfiles

This directory contains per-task Dockerfiles for SWE-RL tasks. Each task has a self-contained directory with everything needed to build and run.

## Two-Phase Workflow

**Step 1: Build** - Create task directories with Dockerfiles:
```bash
./run build 10   # Creates 10 task directories
```

**Step 2: Run** - Run tasks (requires existing directories):
```bash
./run 10         # Runs up to 10 tasks
```

## Directory Structure

Each task directory is self-contained:

```
tasks/
├── .gitignore
├── carbon-design-system__carbon-10283/
│   ├── Dockerfile           # MANDATORY - container build
│   ├── metadata.json        # Task metadata from SWE-bench
│   └── patches/             # Optional patches
│       └── fix.patch        # Gold fix patch
├── PrismJS__prism-1585/
│   ├── Dockerfile
│   ├── metadata.json
│   └── patches/
│       └── fix.patch
└── ...
```

## How It Works

1. **Build phase** (`./run build N`):
   - Loads N tasks from SWE-bench Multimodal
   - Creates `tasks/{instance_id}/` directories
   - Generates Dockerfile from task metadata
   - Saves metadata.json and patches/fix.patch

2. **Run phase** (`./run N`):
   - ONLY runs tasks with existing directories
   - No directory = task is skipped
   - Builds Docker image from task's Dockerfile
   - Runs agent against the task

## Customizing Dockerfiles

After building, you can customize any Dockerfile before running:

```bash
# Build task directories
./run build 10

# Customize a specific task
vim tasks/carbon-design-system__carbon-10283/Dockerfile

# Run all built tasks
./run 10
```

Common customizations:
- Change `FROM node:XX` for different Node version
- Add `ENV NODE_OPTIONS="--openssl-legacy-provider"` for older packages
- Modify install commands for dependency issues
- Add pre/post install hooks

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

# Clone at specific commit (source inside container)
RUN git init && \
    git remote add origin https://github.com/carbon-design-system/carbon && \
    git fetch --depth 1 origin abc123 && git checkout FETCH_HEAD

# Install dependencies
RUN yarn install --ignore-engines || yarn install --ignore-scripts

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

## CLI Commands

```bash
# Build task directories
python -m swe_rl.cli build --limit 10

# Build specific tasks
python -m swe_rl.cli build --tasks task1 task2

# Build for a repository
python -m swe_rl.cli build --repo chartjs/Chart.js --limit 5

# List tasks with Dockerfiles
python -m swe_rl.cli list-configs

# Run only tasks with existing directories
python -m swe_rl.cli collect --limit 10
```

## Result Schema

Results in `output/summary.json` track infrastructure vs agent success separately:

```json
{
  "infrastructure_success": 3,   // Docker built, container started
  "infrastructure_failed": 2,    // Docker/network failed
  "agent_success": 1,            // Agent solved the problem
  "agent_failed": 2              // Ran but agent didn't solve
}
```

**Per-task result:**
```json
{
  "instance_id": "PrismJS__prism-1853",
  "infrastructure_success": true,   // System worked
  "agent_success": false,           // Agent didn't solve
  "error": "...",
  "error_type": "agent"             // "infrastructure" or "agent"
}
```

## Common Dockerfile Fixes

| Error | Fix |
|-------|-----|
| `apt-get` exit 100 | Add retry: `for i in 1 2 3; do apt-get update && break; done` |
| `yarn install` exit 1/9 | `yarn install --ignore-engines --ignore-optional` |
| OpenSSL errors | `ENV NODE_OPTIONS="--openssl-legacy-provider"` |
| Node version mismatch | Change `FROM node:XX` to match project's `.nvmrc` |
| Server timeout | Add `--host 0.0.0.0` to serve command |

## Environment Variable

The tasks directory location can be configured via:

```bash
export SWE_RL_TASKS_DIR=/path/to/tasks
```

Defaults to `./tasks/` relative to the project root.
