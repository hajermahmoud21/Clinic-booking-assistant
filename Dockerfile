FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY config ./config

RUN useradd --create-home assistant && mkdir -p /app/data && chown assistant /app/data
USER assistant

ENV HOST=0.0.0.0 PORT=8000 CLINIC_DATABASE_PATH=/app/data/clinic.db
EXPOSE 8000
CMD ["python", "-m", "clinic_assistant"]
