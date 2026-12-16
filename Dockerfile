# Order Intelligence API: slim CPU-only image
FROM python:3.12-slim

WORKDIR /app

# Install dependencies first so this layer is cached when only the code changes.
# The extra index provides the CPU-only PyTorch wheel (no multi-gigabyte CUDA libraries).
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Then copy the code, data and saved models.
COPY . .

ENV PYTHONPATH=/app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
