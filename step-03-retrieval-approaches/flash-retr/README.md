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

The `index-metadata.yml` covers building the index **and** the one-time GPU setup
(CUDA kernel compilation and index upload, i.e. creating the retriever), while
`retrieval-metadata.yml` covers only the search.

## Base Image

The slow-to-build layer (CUDA toolkit, Python, dependencies except flash-retr)
lives in `Dockerfile.base`. The runtime `Dockerfile` and
`.devcontainer/Dockerfile` add a thin layer on top (`BASE_IMAGE` build
argument, default `ghcr.io/reneuir/lsr-benchmark/flash-retr-base:latest`). The
dev image does not contain flash-retr (the unit tests mock it). The runtime
image installs it, optionally pinned with `--build-arg FLASH_RETR_VERSION=0.1.1`
(latest if omitted), so one pushed base serves all flash-retr versions:

```bash
docker build -f Dockerfile.base -t ghcr.io/reneuir/lsr-benchmark/flash-retr-base:latest .
docker push ghcr.io/reneuir/lsr-benchmark/flash-retr-base:latest
docker build --build-arg FLASH_RETR_VERSION=0.1.1 -t lsr-benchmark-flash-retr .
```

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

`tira-cli` only gives the container a GPU if `NVIDIA_VISIBLE_DEVICES` is set
(e.g., `export NVIDIA_VISIBLE_DEVICES=0`); without it the dry-run and the test
run before an upload fail with `OpenCLError: implementation='opencl' needs pyopencl`.
The same holds for `lsr-benchmark retrieval` (e.g., `NVIDIA_VISIBLE_DEVICES=0 lsr-benchmark retrieval ...`).

```bash
export NVIDIA_VISIBLE_DEVICES=0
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
The test run on the tiny dataset requires GPU access inside the container (see `NVIDIA_VISIBLE_DEVICES` above).
