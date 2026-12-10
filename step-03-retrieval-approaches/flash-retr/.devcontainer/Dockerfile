ARG BASE_IMAGE=ghcr.io/reneuir/lsr-benchmark/flash-retr-base:latest
FROM ${BASE_IMAGE}

COPY requirements-dev.txt /tmp/requirements-dev.txt

RUN pip3 install --no-cache-dir --break-system-packages -r /tmp/requirements-dev.txt \
    && rm /tmp/requirements-dev.txt
