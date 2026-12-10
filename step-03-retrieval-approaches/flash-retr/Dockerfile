# flash-retr compiles its CUDA kernels at first use and therefore needs nvcc.
FROM nvidia/cuda:12.6.3-devel-ubuntu24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt

RUN pip3 install --no-cache-dir --break-system-packages --no-deps ir_datasets ir_measures \
    && pip3 install --no-cache-dir --break-system-packages --no-deps lsr-benchmark \
    && pip3 install --no-cache-dir --break-system-packages flash-retr numpy click tirex-tracker tqdm tira \
    && rm /tmp/requirements.txt

COPY flash_retr_retrieval.py /index-and-retrieve.py

RUN chmod +x /index-and-retrieve.py

ENTRYPOINT ["/index-and-retrieve.py"]
