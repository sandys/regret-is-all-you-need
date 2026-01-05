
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
    git remote add origin https://github.com/PrismJS/prism && \
    (git fetch --depth 1 origin c93244768ec7031caa6359655289c1e756a90194 && git checkout FETCH_HEAD) || \
    (echo "Shallow clone failed, doing full clone..." && \
     git fetch origin && git checkout c93244768ec7031caa6359655289c1e756a90194)

# Install dependencies (with --ignore-scripts fallback for native build issues)
RUN npm install || (npm install --ignore-scripts)

# Install serve as fallback for static files
RUN npm install -g serve

# Expose the dev server port
EXPOSE 3000

# Default command: try serve command, fall back to npm start or static serve
CMD ["/bin/sh", "-c", "npm run serve -- --port 3000 || npm start -- --port 3000 2>/dev/null || npm start 2>/dev/null || serve -l 3000 ."]
