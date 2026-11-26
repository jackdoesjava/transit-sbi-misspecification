FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e .[dev,mcmc]
COPY tests ./tests
COPY configs ./configs
COPY scripts ./scripts
ENV EXOSBI_HOME=/data
VOLUME /data
CMD ["pytest", "-q", "-m", "not network"]
