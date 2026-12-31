FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    HF_HOME=/home/appuser/.cache/huggingface \
    NLTK_DATA=/usr/local/share/nltk_data

COPY requirements-ml.txt .
RUN pip install --no-cache-dir -r requirements-ml.txt \
    && python -m nltk.downloader -d "${NLTK_DATA}" wordnet \
    && useradd -m -u 1000 appuser \
    && mkdir -p "${HF_HOME}" \
    && chown -R appuser:appuser /app /home/appuser

COPY --chown=appuser:appuser main.py providers.py ./

USER appuser

# Hugging Face Spaces expects port 7860; override with -e PORT=8000 if needed.
EXPOSE 7860
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
