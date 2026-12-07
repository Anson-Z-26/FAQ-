ARG PYTHON_IMAGE=python:3.11-slim
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 campus && useradd --uid 10001 --gid campus --no-create-home campus
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY api/ ./api/
COPY service/ ./service/
COPY frontend/ ./frontend/
COPY main.py build_index.py ./
COPY deploy/container_entrypoint.py ./deploy/container_entrypoint.py
RUN mkdir -p /app/.runtime /app/db /app/index && chown -R campus:campus /app/.runtime
USER campus
EXPOSE 8000
ENTRYPOINT ["python", "/app/deploy/container_entrypoint.py"]
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers"]
