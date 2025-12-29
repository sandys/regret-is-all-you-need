# syntax=docker/dockerfile:1.7
FROM budtmo/docker-android:emulator_13.0

# Switch to root to install packages and s6
USER root

ENV DEBIAN_FRONTEND=noninteractive
ENV S6_KEEP_ENV=1
ENV S6_BEHAVIOUR_IF_STAGE2_FAILS=2
ENV VIRTUAL_ENV=/opt/py311
ENV PATH="${VIRTUAL_ENV}/bin:/root/.local/bin:${PATH}"

#=============================
# 1. Install s6-overlay
#=============================
ARG S6_OVERLAY_VERSION=3.1.6.2
RUN apt-get update && apt-get install -y xz-utils curl socat && \
    curl -L -o /tmp/s6-overlay-noarch.tar.xz https://github.com/just-containers/s6-overlay/releases/download/v${S6_OVERLAY_VERSION}/s6-overlay-noarch.tar.xz && \
    tar -C / -Jxpf /tmp/s6-overlay-noarch.tar.xz && \
    curl -L -o /tmp/s6-overlay-x86_64.tar.xz https://github.com/just-containers/s6-overlay/releases/download/v${S6_OVERLAY_VERSION}/s6-overlay-x86_64.tar.xz && \
    tar -C / -Jxpf /tmp/s6-overlay-x86_64.tar.xz && \
    rm /tmp/s6-overlay-*.tar.xz

#=============================
# 2. Install uv & Python 3.11
#=============================
RUN set -eux; \
    curl -LsSf https://astral.sh/uv/install.sh | sh

RUN set -eux; \
    uv python install 3.11; \
    PY311="$(uv python find 3.11)"; \
    uv venv -p "$PY311" --seed /opt/py311

# Define emulator environment variables
ENV EMULATOR_NAME="Pixel_6_API_33"
ENV EMULATOR_DEVICE="pixel_6"
# Ensure AVD is created in root's home and visible
ENV HOME=/root
ENV ANDROID_SDK_HOME=/root/.android
ENV ANDROID_AVD_HOME=/root/.android/avd

#=============================
# 3. Dependencies (Cached)
#=============================
WORKDIR /app
COPY pyproject.toml requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install -U pip setuptools wheel && \
    uv pip install --only-binary=:all: -r requirements.txt

#=============================
# 4. Copy Application Code
#=============================
WORKDIR /app
COPY . /app
# Skip installing the package itself to avoid build hangs.
# We just add /app to PYTHONPATH so imports work.
ENV PYTHONPATH="/app:${PYTHONPATH}"

# Fix permissions for scripts (Critical Fix)
RUN chmod a+x /app/docker_setup/*.sh

#=============================
# 5. S6 Service Setup (Active Mode)
#=============================
# We restore the s6 scripts to auto-start services
COPY docker_setup/s6/emulator/run /etc/services.d/emulator/run
COPY docker_setup/s6/android_world/run /etc/services.d/android_world/run
COPY docker_setup/s6/cdp-bridge/run /etc/services.d/cdp-bridge/run
COPY docker_setup/s6/install-apks/run /etc/services.d/install-apks/run
COPY docker_setup/s6/install-apks/type /etc/services.d/install-apks/type

RUN chmod +x /etc/services.d/emulator/run \
             /etc/services.d/android_world/run \
             /etc/services.d/cdp-bridge/run \
             /etc/services.d/install-apks/run

#=============================
# 6. APKs to Install on Boot
#=============================
# Copy APKs to be installed when emulator boots
# Add your .apk files to docker_setup/apks/ directory
COPY docker_setup/apks/ /android/apks/

# Symlink SDK for internal tools
RUN mkdir -p /opt && \
    if [ -d "$ANDROID_SDK_ROOT" ]; then \
        if [ ! -d "/opt/android" ]; then ln -s "$ANDROID_SDK_ROOT" /opt/android; fi \
    elif [ -d "/opt/android-sdk" ]; then \
        ln -s /opt/android-sdk /opt/android; \
    fi

# Create the AVD
RUN echo "no" | avdmanager create avd --force --name "${EMULATOR_NAME}" --device "${EMULATOR_DEVICE}" --package "system-images;android-33;google_apis;x86_64"

ENTRYPOINT ["/init"]
