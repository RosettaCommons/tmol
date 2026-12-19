# tmol Development Container - Dependencies only (tmol itself is bind-mounted for development)
#
# To build this Docker image, from the project root, run:
#   docker build -t tmol-dev -f containers/docker/tmol-dev.Dockerfile .
#
# To run interactively with your local code:
#   docker run --gpus all -it -v "$PWD:/tmol_host" --entrypoint bash tmol-dev
#   Follow "Local setup" in docs/user_guide/development.md inside the container.

FROM nvcr.io/nvidia/pytorch:25.12-py3

LABEL author="Institute for Protein Design"
LABEL version="1.0-dev"
LABEL description="tmol - Dependencies only (for development and scoring)"

# Create directories for bind mounts
RUN mkdir -p /tmol_host /projects /net /squash

# Copy pyproject.toml to extract dependencies
COPY pyproject.toml /opt/tmol_pyproject.toml

# Python dependency installation (separate layer for better caching)
# Note: Starting from PyTorch 25.03, the container includes /etc/pip/constraint.txt
# which specifies versions of all packages used during container creation.
# We use --constraint to respect these versions and avoid conflicts.
RUN \
    # Upgrade pip
    python -m pip install --upgrade pip && \
    \
    # Install uv for fast dependency resolution
    pip install uv && \
    \
    # Build the core and CUDA operators from the mounted checkout.
    mv /opt/tmol_pyproject.toml /opt/pyproject.toml && \
    echo tmol-core | uv pip compile /opt/pyproject.toml --extra dev --extra docs \
        --excludes - --output-file /opt/tmol_requirements.txt --constraint /etc/pip/constraint.txt && \
    rm /opt/pyproject.toml && \
    \
    # Filter out packages already provided by the NGC base image to avoid conflicts
    # (torch, numpy, nvidia-*, triton are pre-installed in the container)
    cat /opt/tmol_requirements.txt | \
        grep -vE "^(torch(|vision|audio)|numpy|nvidia-.*|pynvml|packaging|triton)==" | \
        awk -F'==' '!seen[$1]++' > /opt/combined_requirements.txt && \
    \
    # Print requirements for debugging
    echo "=== tmol requirements to install ===" && \
    cat /opt/combined_requirements.txt && \
    echo "====================================" && \
    \
    # Install the cleaned requirements
    uv pip install --system --break-system-packages -r /opt/combined_requirements.txt --constraint /etc/pip/constraint.txt && \
    \
    # Clean up to minimize image size
    uv cache clean && \
    pip cache purge && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* 2>/dev/null || true && \
    rm -rf /root/.cache 2>/dev/null || true && \
    rm -rf /opt/*.txt 2>/dev/null || true

# Default working directory (bind-mount your tmol checkout here)
WORKDIR /tmol_host

# Default command
ENTRYPOINT ["python"]
