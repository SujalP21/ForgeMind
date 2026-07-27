# Backend Dockerfile for Multi-Agent Coding Platform
FROM python:3.12-slim

# Prevent Python from writing pyc files and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies
# gcc and python3-dev are needed for some Python packages
# su-exec is used by the entrypoint to drop from root to the app user
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    python3-dev \
    libpq-dev \
    git \
    gosu \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY backend/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Create non-root user and add to root group (gid=0) so that
# gosu's initgroups() preserves Docker socket access (socket is root:root).
RUN addgroup --system app && adduser --system --group app \
    && usermod -aG root app

# Copy application code
COPY --chown=app:app backend/ /app/

# Start as root so the entrypoint can initialise volume permissions,
# then drop to the app user before running the application.
EXPOSE 8000

CMD ["sh", "-c", "\
    mkdir -p /tmp/projects && chmod 1777 /tmp/projects && \
    exec gosu app sh -c 'alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000'"]
