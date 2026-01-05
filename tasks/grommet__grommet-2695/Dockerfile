
FROM node:18

# Install git, patch, and enable yarn via corepack
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    patch \
    && rm -rf /var/lib/apt/lists/* \
    && corepack enable

WORKDIR /testbed

# Try shallow clone first, fall back to full clone if commit is orphaned
RUN git init && \
    git remote add origin https://github.com/grommet/grommet && \
    (git fetch --depth 1 origin bcde5d660f50359d8e46e33dcfe3bbc8968471ef && git checkout FETCH_HEAD) || \
    (echo "Shallow clone failed, doing full clone..." && \
     git fetch origin && git checkout bcde5d660f50359d8e46e33dcfe3bbc8968471ef)

# Install dependencies (with --ignore-scripts fallback for native build issues)
RUN yarn install || (yarn install --ignore-scripts)

# Install serve as fallback for static files
RUN npm install -g serve

# Expose the dev server port
EXPOSE 3000

# Default command: try serve command, fall back to npm start or static serve
CMD ["/bin/sh", "-c", "npm run storybook -- --port 3000 --ci || npm start -- --port 3000 2>/dev/null || npm start 2>/dev/null || serve -l 3000 ."]
