# Smart Grid Anomaly Detection — CPU-only reproducible image.
#
# Build:
#   docker build -t smart-grid-anomaly .
# Run the full pipeline:
#   docker run --rm -v "$(pwd)/data:/app/data" \
#              -v "$(pwd)/outputs:/app/outputs" \
#              smart-grid-anomaly
# Run tests:
#   docker run --rm smart-grid-anomaly pytest -q
# Serve the FastAPI endpoint:
#   docker run --rm -p 8000:8000 smart-grid-anomaly \
#              uvicorn serve.app:app --host 0.0.0.0 --port 8000

FROM python:3.11-slim

# System deps for numpy/scipy wheels and matplotlib fonts.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the CPU wheel of torch first so subsequent rebuilds are cheap.
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# Copy source last so changes don't invalidate the torch install layer.
COPY . /app

ENV PYTHONUNBUFFERED=1
# The OpenMP collision only affects Windows; unset on Linux but harmless.
ENV KMP_DUPLICATE_LIB_OK=TRUE

CMD ["python", "main.py"]
