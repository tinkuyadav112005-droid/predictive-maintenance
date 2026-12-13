FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pdm ./pdm
# The model is trained at build time, so the image is self-contained and reproducible.
RUN python -m pdm.train --output artifacts/model.joblib

RUN useradd --create-home app
USER app

EXPOSE 8000
CMD ["python", "-m", "pdm.service"]
