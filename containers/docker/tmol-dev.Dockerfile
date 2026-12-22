# Build from the repository root. See docs/user_guide/development.md.
FROM pytorch/pytorch:2.15.0-cuda13.2-cudnn9-devel

COPY pyproject.toml containers/install-dev.sh /opt/
RUN sh /opt/install-dev.sh

WORKDIR /tmol_host
ENTRYPOINT ["python"]
