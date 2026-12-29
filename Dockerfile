FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PARSER_MODE=lightweight \
    PORT=8000

WORKDIR /app

COPY requirements-cloud.txt ./
RUN pip install --no-cache-dir -r requirements-cloud.txt

COPY backend ./backend
COPY src ./src
COPY frontend ./frontend
COPY prompts ./prompts

RUN mkdir -p /app/data/documents /app/data/vectorstore /app/data/sessions

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
