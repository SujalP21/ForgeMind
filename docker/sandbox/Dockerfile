# Sandbox Dockerfile for Code Execution
# This image is used by the Sandbox Service to run untrusted agent-generated code.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

# Install core utilities and runtimes
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    wget \
    git \
    build-essential \
    python3 \
    python3-pip \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Install Node.js 20.x
RUN curl -fsSL https://deb.nodesource.com/setup_20.x | bash - && \
    apt-get install -y nodejs && \
    npm install -g npm@latest && \
    rm -rf /var/lib/apt/lists/*

# Set up an unprivileged user for code execution
RUN useradd -m -s /bin/bash sandbox_user
USER sandbox_user
WORKDIR /workspace

# Set default command (usually overridden by SandboxService)
CMD ["/bin/bash"]
