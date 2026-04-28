FROM python:3.12-slim

# System deps for h5py and scipy
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        libhdf5-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /patchml

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/

# Data directories; host volumes are mounted here at runtime
RUN mkdir -p /data/uploads /data/processed

ENV UPLOAD_DIR=/data/uploads
ENV OUTPUT_DIR=/data/processed

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
