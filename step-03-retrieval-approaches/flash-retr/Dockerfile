# Build the base image first (see README) or pull it from ghcr.
ARG BASE_IMAGE=ghcr.io/reneuir/lsr-benchmark/flash-retr-base:latest
FROM ${BASE_IMAGE}

ARG FLASH_RETR_VERSION=

RUN pip3 install --no-cache-dir --break-system-packages "flash-retr${FLASH_RETR_VERSION:+==$FLASH_RETR_VERSION}"

COPY flash_retr_retrieval.py /index-and-retrieve.py

RUN chmod +x /index-and-retrieve.py

ENTRYPOINT ["/index-and-retrieve.py"]
