#!/usr/bin/env python3
import gzip
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import click
import pandas as pd
import pyterrier as pt
import yaml
from tira.third_party_integrations import ensure_pyterrier_is_loaded
from tirex_tracker import ExportFormat, register_metadata, tracking

import lsr_benchmark
from lsr_benchmark._commands._modify_data import JOINT_TO_DATASETS, DuplicateBehaviour
from lsr_benchmark.click import option_lsr_dataset, option_retrieval_depth


def is_direct_index(path: Path) -> bool:
    return (path / "index").is_dir()


def joint_dataset_id(index_path: Path) -> str:
    return index_path.stem


def resolve_joint_index_paths(index_path: Path, dataset: str) -> list[Path]:
    index_paths = {
        path.name: path / "index" for path in index_path.iterdir() if path.is_dir() and is_direct_index(path)
    }

    if not index_paths:
        raise click.UsageError(f"No PyTerrier index found in '{index_path}'.")

    dataset_path = Path(dataset)
    dataset_name = joint_dataset_id(index_path)
    if not dataset_path.is_dir() or dataset_name not in JOINT_TO_DATASETS:
        raise click.UsageError(
            f"PyTerrier indexes found in joint index structure for non-joint dataset '{dataset_name}'."
        )

    individual_datasets = JOINT_TO_DATASETS[dataset_name]["datasets"]
    missing_datasets = [name for name in individual_datasets if name not in index_paths]
    if missing_datasets:
        raise click.UsageError(f"Missing PyTerrier indexes for '{dataset_name}': {', '.join(missing_datasets)}.")

    return [index_paths[name] for name in individual_datasets]


def joined_documents(index_paths: list[Path], behaviour: DuplicateBehaviour):
    seen_ids = set()

    for i, index_path in enumerate(index_paths):
        source_index = pt.terrier.TerrierIndex(index_path)
        for doc in source_index.get_corpus_iter():
            docno = doc["docno"]

            if behaviour == DuplicateBehaviour.FAIL:
                if docno in seen_ids:
                    raise ValueError(f"Duplicate docno '{docno}' found while joining indexes.")
                seen_ids.add(docno)
            elif behaviour == DuplicateBehaviour.PREFIX:
                doc["docno"] = f"d{i}-{docno}"
            elif behaviour == DuplicateBehaviour.SKIP:
                if docno in seen_ids:
                    continue
                seen_ids.add(docno)

            yield doc


def combine_index_metadata(index_path: Path) -> dict:
    metadata_paths = sorted(
        path / "doc-ir-metadata.yml"
        for path in index_path.iterdir()
        if path.is_dir() and (path / "doc-ir-metadata.yml").is_file()
    )
    if not metadata_paths:
        raise ValueError(f"No doc-ir-metadata.yml files found in subdirectories of '{index_path}'.")

    metadata = []
    for metadata_path in metadata_paths:
        with metadata_path.open() as f:
            metadata.append(yaml.safe_load(f))

    resource_keys = (
        ("cpu", "energy used system"),
        ("gpu", "energy used system"),
        ("ram", "energy used system"),
        ("runtime", "wallclock"),
    )
    combined_metadata = {
        "actor": metadata[0]["actor"],
        "data": metadata[0]["data"],
        "resources": {resource: {} for resource, _ in resource_keys},
    }
    combined_metadata["data"]["test collection"]["name"] = joint_dataset_id(index_path)

    for resource, key in resource_keys:
        total = 0.0
        unit = None
        all_null = True
        for item in metadata:
            value, current_unit = str(item["resources"][resource][key]).split(maxsplit=1)
            if unit is None:
                unit = current_unit
            elif current_unit != unit:
                raise ValueError(f"Mismatching units for resources.{resource}.{key}: {unit!r} and {current_unit!r}.")

            if value != "null":
                total += float(value)
                all_null = False

        combined_value = "null" if all_null else f"{total:g}"
        combined_metadata["resources"][resource][key] = f"{combined_value} {unit}"

    return combined_metadata


def _chown_to_match(path: Path, reference: Path, created_parents: list[Path]) -> None:
    if os.geteuid() != 0 or not reference.exists():
        return
    ref_stat = reference.stat()
    uid, gid = ref_stat.st_uid, ref_stat.st_gid
    if (uid, gid) == (0, 0) or uid == 65534 or gid == 65534:
        return
    try:
        for parent in created_parents:
            os.chown(parent, uid, gid)
        os.chown(path, uid, gid)
        for root, dirs, files in os.walk(path):
            root_path = Path(root)
            for name in dirs:
                os.chown(root_path / name, uid, gid)
            for name in files:
                os.chown(root_path / name, uid, gid)
    except OSError:
        pass


def build_joint_index(index_path: Path, dataset: str) -> Path:
    sub_index_paths = resolve_joint_index_paths(index_path, dataset)
    dataset_id = joint_dataset_id(index_path)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "lexical"
        tmp_path.mkdir()

        combined_metadata = combine_index_metadata(index_path)
        with (tmp_path / "doc-ir-metadata.yml").open("w") as f:
            yaml.safe_dump(combined_metadata, f, sort_keys=False)

        index = pt.terrier.TerrierIndex(tmp_path / "index")
        behaviour = JOINT_TO_DATASETS[dataset_id]["settings"].doc
        indexer = index.toks_indexer(meta={"docno": 100})
        indexer.setProperty("termpipelines", "Stopwords,PorterStemmer")
        indexer.index(joined_documents(sub_index_paths, behaviour))

        tira_cache = os.environ.get("TIRA_CACHE")
        if tira_cache:
            cache_root = Path(tira_cache)
            target_dir = cache_root / "extracted_runs" / "lsr-benchmark" / dataset_id / "lexical"
            created_parents = [p for p in target_dir.parents if cache_root in p.parents and not p.exists()]
            shutil.copytree(tmp_path, target_dir, dirs_exist_ok=True)
            _chown_to_match(target_dir, cache_root, created_parents)
        else:
            target_dir = Path(mkdtemp())
            shutil.copytree(tmp_path, target_dir, dirs_exist_ok=True)

    return target_dir


def load_queries(dataset: str | Path) -> pd.DataFrame:
    queries_path = Path(dataset) / "queries.jsonl"
    if not queries_path.is_file():
        raise click.UsageError("No query file found. Aborting!")

    with queries_path.open("r", encoding="utf-8") as f:
        queries = [json.loads(line) for line in f if line.strip()]

    return pd.DataFrame(queries, columns=["qid", "query"]).astype({"qid": str, "query": str})


@click.command()
@option_lsr_dataset()
@option_retrieval_depth()
@click.option(
    "--index",
    "index_path",
    type=click.Path(exists=True, resolve_path=True, path_type=Path),
    required=True,
    help="The path of the index to use.",
)
@click.option(
    "--retrieval",
    type=click.Choice(["BM25", "DPH", "PL2", "DirichletLM", "Hiemstra_LM", "Tf", "TF_IDF"]),
    required=False,
    default="BM25",
    help="The retrieval model to use.",
)
def main(dataset, output, index_path, retrieval, k):
    output.mkdir(parents=True, exist_ok=True)
    lsr_benchmark.register_to_ir_datasets(dataset)
    ensure_pyterrier_is_loaded(boot_packages=())

    register_metadata({"actor": {"team": "reneuir-baselines"}, "tag": f"pyterrier-naive-{retrieval.lower()}-top-{k}"})

    if not is_direct_index(index_path):
        subdirs = [p for p in index_path.iterdir() if p.is_dir()]
        if len(subdirs) == 1:
            index_path = subdirs[0]

    if not is_direct_index(index_path):
        index_path = build_joint_index(index_path, dataset)

    shutil.copy(index_path / "doc-ir-metadata.yml", output / "index-metadata.yml")
    index = pt.terrier.TerrierIndex(index_path / "index")

    queries = load_queries(dataset)

    pipeline = (
        pt.rewrite.tokenise(matchop=True)
        >> pt.terrier.Retriever(index, wmodel=retrieval, num_results=k)
        >> pt.rewrite.reset()
    )
    with tracking(export_file_path=output / "retrieval-metadata.yml", export_format=ExportFormat.IR_METADATA):
        run = pipeline(pd.DataFrame(queries))

    shutil.rmtree(output / ".tirex-tracker")
    run["rank"] += 1
    with gzip.open(output / "run.txt.gz", "wt") as f:
        for qid, _, docid, docno, rank, score in run.itertuples(index=False):
            f.write(f"{qid} Q0 {docno} {rank} {score} {retrieval}\n")


if __name__ == "__main__":
    main()
