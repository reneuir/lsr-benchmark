# flash-retr Retrieval

Exact top-k retrieval on GPUs with [flash-retr](https://github.com/seanmacavaney/flash-retr).
Sparse learned-retrieval embeddings are indexed as `{"docno", "toks"}` records
(non-positive impacts are dropped, impacts are stored as float16) and searched
with the inner product using block-max retrieval (`bm`) or a block scan (`scan`).

**Requirements:** an NVIDIA GPU and the NVIDIA Container Toolkit. `bm` runs on
older CUDA cards, `scan` needs an Ampere or newer GPU. flash-retr compiles its
kernels at first use, therefore the images are based on `nvidia/cuda:*-devel`.
flash-retr does not return results on CPU-only OpenCL devices (e.g., PoCL), so
this approach is **not** part of the CI integration workflows, which run on
GPU-less runners. The maximum retrieval depth is `--k 4096`.

## Base Image

The slow-to-build layer (CUDA toolkit, Python, dependencies) lives in
`Dockerfile.base`; the runtime `Dockerfile` and `.devcontainer/Dockerfile` only
add a thin layer on top (`BASE_IMAGE` build argument, default
`ghcr.io/reneuir/lsr-benchmark/flash-retr-base:latest`). Build and push it once
per flash-retr version, e.g.:

```bash
V=0.1.1
docker build -f Dockerfile.base --build-arg FLASH_RETR_VERSION=$V \
    -t ghcr.io/reneuir/lsr-benchmark/flash-retr-base:$V .
docker push ghcr.io/reneuir/lsr-benchmark/flash-retr-base:$V
```

Omit `FLASH_RETR_VERSION` to install the latest release. Select a version for
the other images with `--build-arg BASE_IMAGE=ghcr.io/reneuir/lsr-benchmark/flash-retr-base:$V`
(also for `tira-cli code-submission` via `--build-args`).

## Development

Open this directory in a Dev Container, or build and run it directly:

```bash
docker build \
    -f .devcontainer/Dockerfile \
    -t lsr-benchmark-flash-retr-dev \
    .
docker run --rm \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -v "$PWD:/workspace" \
    -w /workspace \
    lsr-benchmark-flash-retr-dev \
    sh -c 'pytest -v && ruff check .'
```

## Usage

```bash
docker build -t lsr-benchmark-flash-retr .
docker run --rm --gpus all \
    -v <embedding-dir>:/embeddings:ro -v <output-dir>:/output \
    lsr-benchmark-flash-retr \
    --dataset <dataset> \
    --embedding /embeddings \
    --output /output \
    --k 1000
```

Additional options:
- `--batch-size` controls how many queries are launched on the GPU at once (default 1)
- `--algorithm` selects `bm` (block-max with early termination, default) or `scan`

## Submission

```bash
tira-cli code-submission \
    --path . \
    --task lsr-benchmark \
    --tira-vm-id reneuir-baselines \
    --dataset tiny-example-20251002_0-training \
    --command '/index-and-retrieve.py --dataset $inputDataset --embedding $embeddings --output $outputDir' \
    --mount-directory '$embeddings=lsr-benchmark/lightning-ir/naver-splade-v3-doc' \
    --dry-run
```

To upload the image to TIRA, commit all changes first (`code-submission` requires
a clean git repository), log in with `tira-cli login --token <TIRA_CLIENT_TOKEN>`
and `docker login ghcr.io` (token with `write:packages`), and run the same
command without `--dry-run`, with the registry and platform set:

```bash
tira-cli code-submission \
    --path . \
    --task lsr-benchmark \
    --tira-vm-id reneuir-baselines \
    --dataset tiny-example-20251002_0-training \
    --command '/index-and-retrieve.py --dataset $inputDataset --embedding $embeddings --output $outputDir' \
    --mount-directory '$embeddings=lsr-benchmark/lightning-ir/naver-splade-v3-doc' \
    --external-docker-registry ghcr.io/reneuir/lsr-benchmark/flash-retr \
    --platform linux/amd64
```

The image is built for `linux/amd64` only. The "Publish to TIRA" workflow also
builds on an arm64 runner, so it is expected to fail there for this approach.
The test run on the tiny dataset requires GPU access inside the container.
