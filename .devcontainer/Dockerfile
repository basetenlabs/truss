FROM mcr.microsoft.com/devcontainers/python:3.13-bookworm AS base

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /usr/local/bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends fzf git-lfs vim \
    && rm -rf /var/lib/apt/lists/*

FROM base AS gpu

# Configure the Docker daemon inside the GPU devcontainer before it starts.
RUN curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey -o /tmp/nvidia-container-toolkit.asc \
    && gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit.gpg /tmp/nvidia-container-toolkit.asc \
    && echo 'deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit.gpg] https://nvidia.github.io/libnvidia-container/stable/deb/$(ARCH) /' \
        > /etc/apt/sources.list.d/nvidia-container-toolkit.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends nvidia-container-toolkit \
    && nvidia-ctk runtime configure --runtime=docker \
    && rm -rf /tmp/nvidia-container-toolkit.asc /var/lib/apt/lists/*
