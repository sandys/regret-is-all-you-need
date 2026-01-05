# Dockerfile for carbon-design-system__carbon-10283
# Fixed for yarn install issues with older dependencies

FROM node:16

# Install system dependencies (with retry for transient network issues)
RUN for i in 1 2 3; do \
      apt-get update && break || sleep 5; \
    done && \
    apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    patch \
    && rm -rf /var/lib/apt/lists/* \
    && corepack enable

# Environment variables for older webpack/OpenSSL compatibility
ENV NODE_OPTIONS="--openssl-legacy-provider"
ENV CI=true

WORKDIR /testbed

# Clone repository at specific commit
RUN git init && \
    git remote add origin https://github.com/carbon-design-system/carbon && \
    (git fetch --depth 1 origin 334821f9a498a3b23a4e60560e3a21a44dc36f71 && git checkout FETCH_HEAD) || \
    (echo "Shallow clone failed, doing full clone..." && \
     git fetch origin && git checkout 334821f9a498a3b23a4e60560e3a21a44dc36f71)

# Remove stale lockfile that causes version conflicts
RUN rm -rf yarn.lock

# Install with relaxed settings to handle peer dependency issues
RUN yarn install --ignore-engines --ignore-optional || yarn install --ignore-scripts

# Install serve as fallback
RUN npm install -g serve

EXPOSE 3000

# Start storybook for visual testing
CMD ["yarn", "storybook", "--port", "3000", "--ci"]
