import json
import shutil
from pathlib import Path
from typing import Union

import click
import numpy as np
import yaml


IMPORT_FILE = "artifact-import.yml"


def import_artifact(
    reference: Union[str, Path], dataset_id: str, output: Path, only_matching_docs: bool = False, force: bool = False
) -> Path:
    """Persist a PyTerrier artifact as a benchmark embeddings directory for the ir_datasets id at `output`.

    Idempotent: `<output>/artifact-import.yml` (written last) records the configuration. Importing again with the
    same configuration does nothing, a different configuration into an existing directory needs `force`.
    By default all documents of the artifact are exported (the readers load an embeddings directory completely into
    memory, which can be too much for full corpora); `only_matching_docs` exports only the documents that share
    at least one term with one of the queries.
    The dataset id is validated before anything is downloaded; its queries are the queries of the export.
    """
    from ._artifact_embeddings import export_query_embeddings, load_ir_dataset
    from ._flash_artifact import bm25_query_tokenizer, export_doc_embeddings

    load_ir_dataset(dataset_id)
    output = Path(output)
    configuration = {"documents": str(reference), "queries": dataset_id, "only_matching_docs": bool(only_matching_docs)}
    marker = output / IMPORT_FILE
    if marker.exists():
        if yaml.safe_load(marker.read_text()) == configuration:
            return output
        if not force:
            raise ValueError(f"{output} already contains a different import (see {marker}). Use --force to overwrite.")
    elif output.exists() and any(output.iterdir()) and not force:
        raise ValueError(f"{output} exists and is not empty. Use --force to overwrite.")

    artifact = download_artifact(reference)
    meta = json.loads((Path(artifact.path) / "pt_meta.json").read_text())
    if (meta.get("type"), meta.get("format")) != ("sparse_index", "flash"):
        raise ValueError(
            f"Unsupported artifact {str(reference)!r} ({meta.get('type')}/{meta.get('format')}). "
            "Currently only sparse_index/flash artifacts are supported."
        )

    temporary = output.with_name(output.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    export_query_embeddings(dataset_id, temporary, bm25_query_tokenizer(artifact.path), str(reference))
    query_tokens = None
    if only_matching_docs:
        with np.load(temporary / "query" / "query-embeddings.npz") as queries:
            query_tokens = {int(token) for token in queries["indices"]}
    export_doc_embeddings(artifact.path, temporary, dataset_id, str(reference), query_tokens=query_tokens)
    (temporary / IMPORT_FILE).write_text(yaml.safe_dump(configuration))
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(output, ignore_errors=True)
    temporary.rename(output)
    return output


@click.command()
@click.option(
    "--documents", required=True, help="PyTerrier artifact with the documents: local path, URL (hf:owner/name) or HF repo."
)
@click.option("--queries", required=True, help="The ir_datasets id whose queries (and qrels) are used.")
@click.option("--output", type=click.Path(file_okay=False, path_type=Path), required=True, help="Target directory.")
@click.option(
    "--only-matching-docs",
    is_flag=True,
    help="Export only documents that share at least one term with one of the queries (default: all documents).",
)
@click.option("--force", is_flag=True, help="Overwrite an existing import with a different configuration.")
def import_embeddings_command(documents: str, queries: str, output: Path, only_matching_docs: bool, force: bool):
    """Import document embeddings from a PyTerrier artifact plus the queries of an ir_datasets id.

    The result is an embeddings directory usable via `retrieval --embedding <output>`.
    """
    try:
        print(import_artifact(documents, queries, output, only_matching_docs, force))
    except ValueError as error:
        raise click.ClickException(str(error)) from error


def download_artifact(reference: Union[str, Path]):
    """Download a PyTerrier artifact to the host and return the loaded `pt.Artifact`.

    The reference is resolved by PyTerrier itself and stored in PyTerrier's artifact cache.
    Supported: an existing local path, any URL protocol known to PyTerrier (e.g. 'hf:owner/name@branch',
    'https://...', 'zenodo:...'), or a bare Hugging Face repo like 'macavaney/msmarco-passage.bm25.flash'.
    The directory of the artifact is available as `artifact.path`.
    """
    import pyterrier as pt

    reference = str(reference)
    if Path(reference).exists():
        return pt.Artifact.load(reference)
    if ":" not in reference:
        return pt.Artifact.from_hf(reference)
    return pt.Artifact.from_url(reference)
