FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUSTOMIZED_QAT_BUILD_EXT=0

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY setup.py README.md LICENSE ./ 
COPY customized_qat customized_qat
COPY examples examples

RUN pip install --upgrade pip \
    && pip install --no-cache-dir ".[dev,jupyter]"

EXPOSE 8888

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]
