FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY tests ./tests
COPY data ./data
COPY pyproject.toml .

# tests run at build time, so a broken image never gets built
RUN python -m pytest

CMD ["python", "-m", "yubi_pricer", "demo"]
