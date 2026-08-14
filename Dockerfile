FROM python:3.11-slim

# System deps kept minimal; pandas/scikit-learn wheels cover most needs.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Hugging Face Spaces (Docker SDK) expects the app to listen on 7860.
ENV PORT=7860 \
    PYTHONUNBUFFERED=1

# Writable output/cache/session/log directories (HF Spaces containers run as
# a non-root user by default, so make sure these exist and are writable).
RUN mkdir -p outputs/cache outputs/charts outputs/reports outputs/web_sessions logs \
    && chmod -R 777 outputs logs

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
