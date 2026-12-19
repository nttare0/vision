# Platform image: one image, two roles (api / worker), both with the
# local ONNX detection runtime (V-11): the API process owns registered
# camera sessions and must be able to run inference on them.
# Build from the repository root:
#   API/worker + detection (default):  docker build -f deploy/Dockerfile .
#   Detection profile (worker pin):    docker build -f deploy/Dockerfile --target detect .
FROM python:3.13-slim AS runtime

WORKDIR /app

# FFmpeg powers the video path (roadmap step 4): upload validation via
# ffprobe, bounded clip sampling and RTSP frame extraction. Installed
# once in the base image so both roles (api + worker) have it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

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

# Optional detection profile: vision-detect + its runtime deps
# (onnxruntime, scipy — declared in the package's pyproject). The model
# itself is mounted at runtime (see deploy/docker-compose.local.yml).
FROM runtime AS detect
RUN pip install --no-cache-dir ./packages/vision-detect

# Default target: API/worker image WITH the detection runtime. The API
# process builds CameraManager from this image (see
# build_app_from_env); without VISION_DETECTION_MODEL it stays in
# explicit health-only mode. The compose file pins this target for the
# api service and the detect target for the worker — one process owns
# each camera session (the API), the worker only runs analysis jobs.
FROM detect AS api
EXPOSE 8000

# Default role is the API; the compose file overrides it for the worker.
CMD ["python", "-m", "vision_api", "serve"]
