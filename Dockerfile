# Reproducible CPU environment for the PJME data-to-model pipeline.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Build tools are useful for packages that need compilation on some platforms.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --upgrade pip && pip install -r requirements.txt

COPY . .

# The raw dataset is mounted at runtime; it is not copied into the image.
CMD ["bash", "-lc", "python src/data/validate.py && python src/data/preprocess.py && python src/features/build_features.py && python src/models/train.py"]
