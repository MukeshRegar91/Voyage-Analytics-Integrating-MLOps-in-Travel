# --- Flight Price Prediction API - Docker image ---
# Build from inside the "ML Model" folder:
#     docker build -t flight-price-api .
# Run:
#     docker run -p 5000:5000 flight-price-api

FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (separate layer so Docker can cache this step --
# rebuilds are much faster if only app_flask.py changes later, not requirements.txt)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the Flask app and the saved model artifacts
COPY app_flask.py .
COPY ["saved model and requirements", "./saved model and requirements"]

# Document the port the Flask app listens on (matches app_flask.py: port=5000)
EXPOSE 5000

# Basic container-level health check, hitting the /health route already in app_flask.py
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')" || exit 1

CMD ["python", "app_flask.py"]
