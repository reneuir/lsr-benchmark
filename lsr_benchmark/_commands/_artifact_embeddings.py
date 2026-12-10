"""Write benchmark embedding directories (doc/ and query/) from sparse vectors, e.g. derived from a PyTerrier artifact."""

from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import ir_datasets
import numpy as np
import yaml

Tokenizer = Callable[[str], Mapping[str, float]]


def load_ir_dataset(dataset_id: str):
    """Load the ir_datasets dataset, failing early with a clear message if the id does not exist."""
    try:
        return ir_datasets.load(dataset_id)
    except KeyError as error:
        raise ValueError(f"The ir_datasets id {dataset_id!r} does not exist.") from error


def write_csr_embeddings(
    output_dir: Path,
    text_type: str,
    ids: Sequence[str],
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    dataset_id: str,
    model_name: str,
) -> Path:
    """Write `<output_dir>/<text_type>/` in the layout read by `lsr_benchmark.irds.embeddings`.

    `text_type` is "doc" or "query". Row i of the CSR matrix (data, indices, indptr) belongs to ids[i].
    """
    if len(indptr) - 1 != len(ids):
        raise ValueError(f"Got {len(indptr) - 1} vectors for {len(ids)} ids.")

    target = Path(output_dir) / text_type
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target / f"{text_type}-embeddings.npz",
        data=np.asarray(data, dtype=np.float32),
        indices=np.asarray(indices),
        indptr=np.asarray(indptr, dtype=np.int64),
    )
    (target / f"{text_type}-ids.txt").write_text("\n".join(ids))
    metadata = {"data": {"test collection": {"name": dataset_id}, "embedding model": {"name": model_name}}}
    (target / f"{text_type}-ir-metadata.yml").write_text(yaml.safe_dump(metadata, sort_keys=False))
    return target


def write_sparse_embeddings(
    output_dir: Path,
    text_type: str,
    ids: Sequence[str],
    vectors: Iterable[Mapping[str, float]],
    dataset_id: str,
    model_name: str,
) -> Path:
    """Like `write_csr_embeddings`, with one {token: weight} mapping per id (in the same order)."""
    indices, data, indptr = [], [], [0]
    for vector in vectors:
        indices.extend(str(token) for token in vector)
        data.extend(vector.values())
        indptr.append(len(indices))
    return write_csr_embeddings(
        output_dir, text_type, ids, np.asarray(data), np.asarray(indices, dtype=str), np.asarray(indptr), dataset_id, model_name
    )


def export_query_embeddings(dataset_id: str, output_dir: Path, tokenize: Tokenizer, model_name: str) -> Path:
    """Write the queries of the ir_datasets id as sparse vectors, using the query ids of the dataset unchanged."""
    ir_dataset = load_ir_dataset(dataset_id)
    ids, vectors = [], []
    for query in ir_dataset.queries_iter():
        ids.append(str(query.query_id))
        vectors.append(tokenize(query.default_text()))
    return write_sparse_embeddings(output_dir, "query", ids, vectors, dataset_id, model_name)
