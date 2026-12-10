ARG BASE_IMAGE=ghcr.io/reneuir/lsr-benchmark/flash-retr-base:latest
FROM ${BASE_IMAGE}

COPY requirements.txt requirements-dev.txt /tmp/

RUN pip3 install --no-cache-dir --break-system-packages -r /tmp/requirements-dev.txt \
    && rm /tmp/requirements.txt /tmp/requirements-dev.txt
