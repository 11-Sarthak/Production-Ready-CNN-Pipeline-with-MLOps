# Base image
FROM python:3.12-slim

# Disable TF warnings
ENV PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TF_ENABLE_ONEDNN_OPTS=0

# Install build essentials for packages like numpy, opencv, tensorflow
RUN apt-get update && apt-get install -y \
    build-essential \
    python3-dev \
    git \
    cmake \
    libgl1 \
    libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements
COPY requirements.txt .

# Upgrade pip and setuptools first
RUN pip install --upgrade pip setuptools wheel

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy app code and model
COPY app ./app
COPY main.py .
COPY model_fixed.h5 .

# Expose port
EXPOSE 8000

# Run FastAPI
CMD ["uvicorn", "app.application:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]