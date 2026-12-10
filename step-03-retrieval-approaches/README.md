# Retrieval Engines in the lsr_benchmark

This directory contains the retrieval engines that we currently have in the lsr_benchmark. We aim to organize the lsr_benchmark as mono-repo that is fully self contained with simple and clean implementations, for that reason, if you want to contribute new retrieval engines (we would be very happy about that), please make a pull request.

Instructions for contributors and coding agents are available in
[Adding a Retrieval Approach](AGENTS.md).

Currently, we have 15 retrieval engines that can run lsr retrieval:

- [bmp](bmp)
- [duckdb](duckdb)
- [faiss](faiss)
- [flash-retr](flash-retr)
- [ioqp](ioqp)
- [kannolo](kannolo)
- [milvus](milvus)
- [naive-search](naive-search)
- [pyserini-lsr](pyserini-lsr)
- [pyterrier-splade](pyterrier-splade)
- [pyterrier-splade-pisa](pyterrier-splade-pisa)
- [pytorch-naive](pytorch-naive)
- [seismic](seismic)
- [sqlite](sqlite)
- [vespa](vespa)

Additionally, we have two lexical retrieval engines as baselines:

- [lexical/pyterrier-naive](lexical/pyterrier-naive)
- [lexical/pyterrier-pisa](lexical/pyterrier-pisa)

## Running all Retrieval Engines

The following code snippet runs all lsr retrieval engines on all embeddings and all datasets and stores the outputs in a directory `../runs`:

```
lsr-benchmark retrieval -o ../runs bmp duckdb faiss ioqp kannolo naive-search pyterrier-splade pyterrier-splade-pisa seismic sqlite pytorch-naive pyserini-lsr
```

The following snippet runs all lexical retrieval engines on all datasets and stores the outputs in a directory `../runs`:

```
lsr-benchmark retrieval -o ../runs pyterrier-naive/ pyterrier-pisa/ --embedding none
```

## Adding a Retrieval Engine to CI

Every new retrieval engine must have a TIRA dry-run in the CI runner matrix.
Add the approach name to the `approach` matrix in
[`.github/workflows/retrieval-integration-tests.yml`](../.github/workflows/retrieval-integration-tests.yml)
when its container supports both `linux/amd64` and `linux/arm64`:

```yaml
strategy:
  matrix:
    os:
      - ubuntu-latest
      - ubuntu-24.04-arm
    approach:
      - existing-approach
      - <approach>
```

The shared TIRA step uses `matrix.approach`, so each listed engine is executed
on both `ubuntu-latest` and
`ubuntu-24.04-arm`. If a dependency is only available for AMD64, add the same
approach name to the `approach` matrix in
[`.github/workflows/retrieval-integration-tests-amd64-only.yml`](../.github/workflows/retrieval-integration-tests-amd64-only.yml)
instead and document the architecture restriction in the approach README.
Do not add an AMD64-only approach to the multi-architecture workflow.

The dry-run must build the approach's runtime `Dockerfile`, execute
`/index-and-retrieve.py` on `tiny-example-20251002_0-training`, mount the
standard SPLADE embeddings, and produce a valid `run.txt` or `run.txt.gz`.

## Remaining Retrieval Engines

We are in the progress of adding the following remaining retrieval engines:

- [x] BMP: Major SIGIR 2024 learned-sparse retrieval engine with Python bindings. LSP builds on BMP concepts, but its `bmp` storage layout is not a direct BMP baseline.
- [ ] Qdrant: Production-grade, Apache-2.0-licensed engine with native exact sparse-vector indexing, filtering, persistence, and hybrid retrieval.
- [x] Milvus: Production-grade vector database supporting arbitrary sparse float vectors with inner-product scoring and DAAT-MaxScore, DAAT-WAND, and TAAT query processing.
- [x] Vespa: Mature production search platform supporting weighted sparse vectors and WAND-based maximum-inner-product retrieval.
- [ ] anserini: Carlos
- [ ] naive with dictionaries or with rust: Cosimo
- [ ] opensearch (Maybe a testcontainer as starting point?): Carlos
- [ ] opensearch seismic (would be interesting to compare the plain seismic with a "production ready" variant"): Carlos
