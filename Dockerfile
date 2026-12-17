# Use Python 3.9 as base image
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgeos-dev \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download required models (placeholder)
RUN mkdir -p models && \
    echo "Placeholder for model downloads" > models/README.md

# Copy source code
COPY src/ ./src/
COPY api/ ./api/
COPY examples/ ./examples/
COPY config.yaml .
COPY setup.py .

# Install the package
RUN pip install -e .

# Create directories for data and outputs
RUN mkdir -p data outputs logs checkpoints

# Expose port for API
EXPOSE 8000

# Set environment variables
ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1

# Default command (can be overridden)
CMD ["python", "-m", "lip_reader_sentiment.cli", "--help"]
