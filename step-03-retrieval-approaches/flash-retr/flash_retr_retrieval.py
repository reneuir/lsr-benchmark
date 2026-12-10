#!/usr/bin/env python3
import gzip
import tempfile
from pathlib import Path

import click
from tirex_tracker import ExportFormat, register_metadata, tracking

import lsr_benchmark
from lsr_benchmark.click import retrieve_command
from lsr_benchmark.irds import embeddings as load_embeddings

MAX_K = 4096


def to_records(embeddings):
    """Converts (id, tokens, values) tuples into flash-retr records, dropping non-positive impacts."""
    for doc_id, tokens, values in embeddings:
        toks = {}
        for token, value in zip(tokens, values):
            if value > 0:
                toks[str(token)] = toks.get(str(token), 0.0) + float(value)
        yield {"docno": str(doc_id), "toks": toks}


def build_index(documents, path):
    records = list(to_records(documents))
    if not records:
        raise ValueError("Cannot build an index without documents.")

    from flash_retr import FlashIndex  # not installed in the dev image

    return FlashIndex.build(records, path=str(path)), [record["docno"] for record in records]


def create_retriever(index, doc_ids, k, algorithm="bm", batch_size=1):
    """Creates the retriever; this compiles the CUDA kernels and uploads the index to the GPU (one-time setup)."""
    if k < 1:
        raise ValueError("k must be at least 1.")
    if k > MAX_K:
        raise ValueError(f"flash-retr supports at most k={MAX_K}.")

    return index.retriever(num_results=min(k, len(doc_ids)), algorithm=algorithm, max_batch=batch_size)


def retrieve(retriever, doc_ids, queries):
    results = []
    for ranking in retriever.search(queries):
        results.append(
            [
                (query_id, float(score), doc_ids[doc_index])
                for query_id, doc_index, score in ranking
                if 0 <= doc_index < len(doc_ids) and score > 0
            ]
        )
    return results


@retrieve_command()
@click.option("--batch-size", type=click.IntRange(min=1), default=1, show_default=True)
@click.option("--algorithm", type=click.Choice(["bm", "scan"]), default="bm", show_default=True)
def main(dataset, embedding, output, k, batch_size, algorithm):
    output.mkdir(parents=True, exist_ok=True)
    lsr_benchmark.register_to_ir_datasets(dataset)
    register_metadata(
        {
            "actor": {"team": "reneuir-baselines"},
            "tag": f"flash-retr-{embedding.replace('/', '-')}-{k}",
        }
    )

    print("Load embeddings...")
    documents = load_embeddings(dataset, embedding, "doc")
    queries = load_embeddings(dataset, embedding, "query")
    query_ids = [query_id for query_id, _, _ in queries]
    print("Done loading embeddings.")

    with tempfile.TemporaryDirectory() as tmp:
        with tracking(
            export_file_path=output / "index-metadata.yml",
            export_format=ExportFormat.IR_METADATA,
        ):
            index, doc_ids = build_index(documents, Path(tmp) / "index.flash")
            retriever = create_retriever(index, doc_ids, k, algorithm, batch_size)

        with tracking(
            export_file_path=output / "retrieval-metadata.yml",
            export_format=ExportFormat.IR_METADATA,
        ):
            results = retrieve(retriever, doc_ids, queries)

    with gzip.open(output / "run.txt.gz", "wt") as run_file:
        for query_id, ranking in zip(query_ids, results):
            for rank, (_, score, doc_id) in enumerate(ranking, start=1):
                run_file.write(f"{query_id} Q0 {doc_id} {rank} {score} flash-retr\n")


if __name__ == "__main__":
    main()
