# Multi-stage Dockerfile for Meta AI Builder
# Integrates: Docker for containerization

# ==========================================
# STAGE 1: Base Python Environment
# ==========================================
FROM python:3.10-slim as base

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ==========================================
# STAGE 2: Dependencies
# ==========================================
FROM base as dependencies

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# ==========================================
# STAGE 3: Application
# ==========================================
FROM dependencies as application

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p data/raw data/processed mlruns vector_db logs

# Expose ports
EXPOSE 8501 8000 7860

# ==========================================
# STAGE 4: Production
# ==========================================
FROM application as production

# Set production environment
ENV ENVIRONMENT=production

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command (can be overridden)
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
