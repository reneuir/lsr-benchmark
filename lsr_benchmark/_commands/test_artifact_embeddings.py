from types import SimpleNamespace

import pytest
import yaml

from lsr_benchmark.irds import embeddings

from . import _artifact_embeddings as module
from ._artifact_embeddings import export_query_embeddings, write_sparse_embeddings


def test_written_embeddings_can_be_read_by_the_benchmark(tmp_path):
    vectors = [{"hello": 1.5, "world": 0.5}, {}, {"foo": 2.0}]
    write_sparse_embeddings(tmp_path, "doc", ["d1", "d2", "d3"], vectors, "some-dataset", "some-model")

    actual = embeddings("some-dataset", str(tmp_path), "doc")

    assert [doc_id for doc_id, _, _ in actual] == ["d1", "d2", "d3"]
    assert list(actual[0][1]) == ["hello", "world"]
    assert list(actual[0][2]) == [1.5, 0.5]
    assert len(actual[1][1]) == 0
    assert list(actual[2][1]) == ["foo"]


def test_metadata_contains_the_dataset_id(tmp_path):
    write_sparse_embeddings(tmp_path, "query", ["q1"], [{"a": 1.0}], "some-dataset", "some-model")

    meta = yaml.safe_load((tmp_path / "query" / "query-ir-metadata.yml").read_text())

    assert meta["data"]["test collection"]["name"] == "some-dataset"
    assert meta["data"]["embedding model"]["name"] == "some-model"


def test_mismatching_ids_and_vectors_fail(tmp_path):
    with pytest.raises(ValueError, match="1 vectors for 2 ids"):
        write_sparse_embeddings(tmp_path, "doc", ["d1", "d2"], [{"a": 1.0}], "ds", "model")


def test_queries_are_taken_from_the_dataset_with_its_ids(tmp_path, monkeypatch):
    queries = [SimpleNamespace(query_id=1, default_text=lambda: "Hello World"), SimpleNamespace(query_id=2, default_text=lambda: "foo")]
    monkeypatch.setattr(module, "load_ir_dataset", lambda _: SimpleNamespace(queries_iter=lambda: iter(queries)))

    export_query_embeddings("some-dataset", tmp_path, lambda text: {t: 1.0 for t in text.lower().split()}, "model")
    actual = embeddings("some-dataset", str(tmp_path), "query")

    assert [qid for qid, _, _ in actual] == ["1", "2"]
    assert list(actual[0][1]) == ["hello", "world"]


def test_unknown_dataset_id_fails_early(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        export_query_embeddings("this-dataset/does-not-exist", tmp_path, lambda text: {}, "model")
    assert not (tmp_path / "query").exists()
