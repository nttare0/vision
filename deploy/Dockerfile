# Platform image: one image, two roles (api / worker).
# Build from the repository root:  docker build -f deploy/Dockerfile .
FROM python:3.13-slim

WORKDIR /app

COPY requirements-runtime.txt .
RUN pip install --no-cache-dir -r requirements-runtime.txt

# Local packages are not on PyPI: install with --no-deps (their
# dependencies are already satisfied above).
COPY packages ./packages
RUN pip install --no-cache-dir --no-deps \
    ./packages/vision-contracts \
    ./packages/vision-core \
    ./packages/vision-api

ENV VISION_DATA_DIR=/data \
    PYTHONUNBUFFERED=1
VOLUME ["/data"]
EXPOSE 8000

# Default role is the API; the compose file overrides it for the worker.
CMD ["python", "-m", "vision_api", "serve"]
