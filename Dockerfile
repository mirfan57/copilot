# Use a stable Python base image
FROM python:3.11-slim-bullseye

# Prevent interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Install system dependencies for PyMuPDF, LibreOffice, and document processing
# NOTE: ML model deps (torch, sentence-transformers, FlagEmbedding) are in inference-server
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Basic shell and utilities
    bash \
    # C/C++ compiler and build tools
    build-essential \
    # LibreOffice for document conversion
    libreoffice \
    libreoffice-writer \
    libreoffice-common \
    default-jre \
    # OpenCV/PyMuPDF dependencies
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    # Fonts for better text rendering
    fonts-liberation \
    fonts-dejavu \
    fonts-dejavu-core \
    # System dependencies
    fontconfig \
    curl \
    # SSL libraries
    libssl-dev \
    openssl \
    && rm -rf /var/lib/apt/lists/*

# Refresh font cache
RUN fc-cache -f -v

# Set the working directory in the container
WORKDIR /app

# Install uv package manager (much faster than pip)
RUN pip install --no-cache-dir uv

# Copy the dependencies file and install them
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -r requirements.txt

# Copy the application code into the container
COPY ./app /app/app

# Create necessary directories and set permissions
RUN mkdir -p /app/processed_docs && \
    chmod 755 /app/processed_docs

# Expose the port the app runs on
EXPOSE 7429

# Set the command to run the application
# Increase keep-alive timeout to better support long-running processing/query requests
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7429", "--timeout-keep-alive", "1800"]
