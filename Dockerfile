# TEMRAY lens designer as a container (Google Cloud Run or any Docker host).
#   docker build --platform linux/amd64 -t temray . && docker run --rm -p 8080:8080 temray
# linux/amd64 only: NGSolve has no Linux ARM wheel (checked 2026-11-17).
# The server listens on $PORT (Cloud Run sets it) on 0.0.0.0 and serves the GUI and the API.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TEMRAY_PUBLIC=1 \
    PORT=8080

# system libraries the NGSolve/Netgen Linux wheels link against (BLAS, and X11/GL
# client libraries even without a display); the CUDA module of NGSolve is optional
RUN apt-get update && apt-get install -y --no-install-recommends \
        libopenblas0 libquadmath0 libgl1 libx11-6 libxext6 libsm6 libice6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# pytest is only needed for the test suite
RUN grep -v '^pytest' requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt

COPY temray ./temray
COPY gui ./gui
COPY params ./params

# start-up: FE solve + numba compile of the tracer (~10-20 s), then listen on $PORT
CMD ["python", "gui/server.py"]
