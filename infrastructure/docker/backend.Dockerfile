FROM python:3.10-slim AS builder

WORKDIR /app

RUN pip install --upgrade pip && pip install poetry

COPY src/backend/pyproject.toml src/backend/poetry.lock* ./
RUN poetry export -f requirements.txt --output requirements.txt --without-hashes

FROM python:3.10-slim AS runtime

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY --from=builder /app/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/backend ./

RUN chmod +x scripts/prestart.sh

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

