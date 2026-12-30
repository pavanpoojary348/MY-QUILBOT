FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

COPY requirements-ml.txt .
RUN pip install --no-cache-dir -r requirements-ml.txt

COPY main.py providers.py ./

# Hugging Face Spaces expects port 7860; override with -e PORT=8000 if needed.
EXPOSE 7860
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
