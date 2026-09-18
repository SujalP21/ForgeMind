# Browser Verification Container for ForgeMind
# Runs Playwright E2E tests against generated applications.
# This image is used by the Browser Test Service to verify
# that the generated app renders correctly in a real browser.
#
# Security:
# - Runs as unprivileged user (pwuser)
# - No Docker socket mounted
# - No host filesystem access (read-only project volume)
# - No backend credentials
# - Minimal network access (sandbox-net only)
FROM mcr.microsoft.com/playwright/python:v1.52.0-noble

WORKDIR /verifier

# Install the Playwright Python package (base image has system deps + browsers)
RUN pip install --no-cache-dir playwright==1.52.0

# Copy the browser verifier script
COPY backend/app/services/browser_verifier.py /verifier/browser_verifier.py

# Ensure screenshot/config directories exist with proper permissions
RUN mkdir -p /test_config && chmod 777 /test_config

# Run as the Playwright default unprivileged user
USER pwuser

ENTRYPOINT ["python3", "/verifier/browser_verifier.py"]
