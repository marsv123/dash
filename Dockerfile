FROM python:3.11-slim

WORKDIR /app

# Install system dependencies + Chromium for browser-use
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    gosu \
    build-essential \
    chromium \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install aider in isolated venv (avoids dependency conflicts with main app)
RUN python -m venv /opt/aider-venv \
    && /opt/aider-venv/bin/pip install --no-cache-dir aider-chat \
    && ln -s /opt/aider-venv/bin/aider /usr/local/bin/aider

# Copy application code
COPY app/ ./app/

# Create non-root user and data directories
RUN groupadd -r dash && useradd -r -g dash -d /app dash \
    && mkdir -p /data/qdrant /data/aider /data/logs \
    && chown -R dash:dash /app /data

# Copy entrypoint
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --retries=3 --start-period=30s \
    CMD curl -f http://localhost:8080/health || exit 1

ENTRYPOINT ["/entrypoint.sh"]
