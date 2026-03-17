FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y build-essential && rm -rf /var/lib/apt/lists/*

COPY requirements_v1.0.txt requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

COPY models/ models/

COPY api_v1.0.py .

EXPOSE 5000

ENV PYTHONUNBUFFERED=1

CMD ["python", "api_v1.0.py"]