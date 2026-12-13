FROM python:3.13-slim
WORKDIR /app
RUN useradd --create-home agent
COPY pyproject.toml README.md ./
COPY agentwatch ./agentwatch
RUN pip install --no-cache-dir . && mkdir -p /data && chown agent /data
USER agent
EXPOSE 8000
CMD ["python", "-m", "agentwatch", "serve"]
