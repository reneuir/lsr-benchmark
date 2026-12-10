# Build the base image first (see README) or pull it from ghcr.
ARG BASE_IMAGE=ghcr.io/reneuir/lsr-benchmark/flash-retr-base:latest
FROM ${BASE_IMAGE}

COPY flash_retr_retrieval.py /index-and-retrieve.py

RUN chmod +x /index-and-retrieve.py

ENTRYPOINT ["/index-and-retrieve.py"]
