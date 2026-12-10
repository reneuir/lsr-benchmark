import gzip
from contextlib import nullcontext

import pytest
from click.testing import CliRunner

import flash_retr_retrieval
from flash_retr_retrieval import build_index, create_retriever, retrieve, to_records


class FakeRetriever:
    def __init__(self, hits, **kwargs):
        self.hits = hits
        self.kwargs = kwargs

    def search(self, queries):
        return [[(query_id, doc, score) for doc, score in self.hits] for query_id, _, _ in queries]


class FakeIndex:
    def __init__(self, hits):
        self.hits = hits
        self.retriever_kwargs = None

    def retriever(self, **kwargs):
        self.retriever_kwargs = kwargs
        return FakeRetriever(self.hits, **kwargs)


def test_embeddings_are_converted_to_flash_retr_records():
    embeddings = [("d1", [3, "5", 3], [1.0, 0.5, 0.25]), ("d2", [1], [0.0])]

    assert list(to_records(embeddings)) == [
        {"docno": "d1", "toks": {"3": 1.25, "5": 0.5}},
        {"docno": "d2", "toks": {}},
    ]


def test_build_index_rejects_empty_corpus(tmp_path):
    with pytest.raises(ValueError, match="without documents"):
        build_index([], tmp_path / "index")


def test_retrieve_maps_doc_positions_to_ids_and_filters_invalid_hits():
    retriever = FakeRetriever([(1, 2.0), (0, 1.0), (7, 0.5), (0, 0.0)])

    results = retrieve(retriever, ["d1", "d2"], [("q1", ["1"], [1.0]), ("q2", ["2"], [1.0])])

    assert results == [[("q1", 2.0, "d2"), ("q1", 1.0, "d1")], [("q2", 2.0, "d2"), ("q2", 1.0, "d1")]]


def test_create_retriever_limits_depth_to_corpus_size_and_passes_options():
    index = FakeIndex([])

    create_retriever(index, ["d1", "d2"], k=1000, algorithm="scan", batch_size=4)

    assert index.retriever_kwargs == {"num_results": 2, "algorithm": "scan", "max_batch": 4}


@pytest.mark.parametrize("k, error", [(0, "at least 1"), (5000, "at most")])
def test_create_retriever_rejects_unsupported_k(k, error):
    with pytest.raises(ValueError, match=error):
        create_retriever(FakeIndex([]), ["d1"], k=k)


def test_retriever_is_created_during_index_tracking(tmp_path, monkeypatch):
    events = []

    class Tracker:
        def __init__(self, export_file_path, **kwargs):
            self.name = export_file_path.name

        def __enter__(self):
            events.append(f"start {self.name}")

        def __exit__(self, *args):
            events.append(f"end {self.name}")

    class RecordingIndex(FakeIndex):
        def retriever(self, **kwargs):
            events.append("create retriever")
            return super().retriever(**kwargs)

    data = {"doc": [("d1", ["1"], [1.0])], "query": [("q1", ["1"], [1.0])]}
    monkeypatch.setattr(flash_retr_retrieval, "load_embeddings", lambda dataset, embedding, kind: data[kind])
    monkeypatch.setattr(flash_retr_retrieval.lsr_benchmark, "register_to_ir_datasets", lambda dataset: None)
    monkeypatch.setattr(flash_retr_retrieval, "register_metadata", lambda metadata: None)
    monkeypatch.setattr(flash_retr_retrieval, "tracking", Tracker)
    monkeypatch.setattr(flash_retr_retrieval, "build_index", lambda docs, path: (RecordingIndex([(0, 1.0)]), ["d1"]))

    result = CliRunner().invoke(
        flash_retr_retrieval.main,
        ["--dataset", str(tmp_path), "--embedding", "naver-splade-v3", "--output", str(tmp_path / "out"), "--k", "1"],
    )

    assert result.exit_code == 0, result.output
    assert events == [
        "start index-metadata.yml",
        "create retriever",
        "end index-metadata.yml",
        "start retrieval-metadata.yml",
        "end retrieval-metadata.yml",
    ]


def test_command_writes_trec_run(tmp_path, monkeypatch):
    data = {
        "doc": [("d1", ["1"], [1.0]), ("d2", ["2"], [1.0])],
        "query": [("q1", ["1"], [1.0])],
    }
    monkeypatch.setattr(flash_retr_retrieval, "load_embeddings", lambda dataset, embedding, kind: data[kind])
    monkeypatch.setattr(flash_retr_retrieval.lsr_benchmark, "register_to_ir_datasets", lambda dataset: None)
    monkeypatch.setattr(flash_retr_retrieval, "register_metadata", lambda metadata: None)
    monkeypatch.setattr(flash_retr_retrieval, "tracking", lambda **kwargs: nullcontext())
    monkeypatch.setattr(flash_retr_retrieval, "build_index", lambda docs, path: (FakeIndex([(0, 3.0), (1, 1.0)]), ["d1", "d2"]))

    output = tmp_path / "out"
    result = CliRunner().invoke(
        flash_retr_retrieval.main,
        ["--dataset", str(tmp_path), "--embedding", "naver-splade-v3", "--output", str(output), "--k", "2"],
    )

    assert result.exit_code == 0, result.output
    with gzip.open(output / "run.txt.gz", "rt") as run_file:
        assert run_file.read().splitlines() == ["q1 Q0 d1 1 3.0 flash-retr", "q1 Q0 d2 2 1.0 flash-retr"]
