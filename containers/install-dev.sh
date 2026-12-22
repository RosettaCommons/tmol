#!/bin/sh
# Install dependencies only. Both images build tmol-core from the mounted checkout.
set -eu
apt-get update
apt-get install -y --no-install-recommends git
rm -rf /var/lib/apt/lists/*

echo tmol-core | uv pip install --system --break-system-packages --no-cache \
    --excludes - -r /opt/pyproject.toml --extra dev --extra docs 'cmake>=3.24,<4'
python -m pip check
