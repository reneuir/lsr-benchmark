import numpy as np
import pytest

pytest.importorskip("flash_retr")
pytest.importorskip("nltk")

from flash_retr import FlashIndex  # noqa: E402
from flash_retr.vocab import open_vocab  # noqa: E402

from lsr_benchmark.irds import embeddings  # noqa: E402

from ._flash_artifact import bm25_query_tokenizer, export_doc_embeddings, iter_doc_vectors  # noqa: E402

DOCS = [
    {"docno": "d0", "toks": {"run": 1.5, "cancer": 0.5}},
    {"docno": "d1", "toks": {"cancer": 2.0}},
    {"docno": "d2", "toks": {"run": 1.0, "dog": 4.0, "cat": 0.25}},
]


@pytest.fixture(scope="module")
def index_path(tmp_path_factory):
    return FlashIndex.build(DOCS, path=tmp_path_factory.mktemp("flash") / "index").path


def doc_vectors(index_path, **kwargs):
    vocab = open_vocab(index_path)
    result = {}
    for names, indptr, tokens, impacts in iter_doc_vectors(index_path, **kwargs):
        for i, name in enumerate(names):
            row = slice(indptr[i], indptr[i + 1])
            result[name] = dict(zip(vocab.tokens(tokens[row]), impacts[row].tolist()))
    return result


def test_doc_vectors_are_the_transposed_postings(index_path):
    assert doc_vectors(index_path) == {doc["docno"]: doc["toks"] for doc in DOCS}


def test_doc_vectors_can_be_restricted_to_docnos(index_path):
    assert doc_vectors(index_path, docnos={"d2", "d0"}) == {"d0": DOCS[0]["toks"], "d2": DOCS[2]["toks"]}


def test_doc_vectors_can_be_restricted_to_docs_matching_query_tokens(index_path):
    vocab = open_vocab(index_path)
    tokens = {int(i) for i in vocab.ids(["dog", "cancer"])}

    assert set(doc_vectors(index_path, query_tokens=tokens)) == {"d0", "d1", "d2"}
    assert set(doc_vectors(index_path, query_tokens={int(vocab.ids(["dog"])[0])})) == {"d2"}
    assert doc_vectors(index_path, docnos={"d0", "d2"}, query_tokens={int(vocab.ids(["cancer"])[0])}) == {
        "d0": DOCS[0]["toks"]
    }


def test_exported_docs_can_be_read_by_the_benchmark(index_path, tmp_path):
    export_doc_embeddings(index_path, tmp_path, "some-dataset", "some-artifact")

    actual = embeddings("some-dataset", str(tmp_path), "doc")

    vocab = open_vocab(index_path)
    assert [doc_id for doc_id, _, _ in actual] == ["d0", "d1", "d2"]
    first_tokens = [int(token) for token in actual[0][1]]
    assert dict(zip(vocab.tokens(np.array(first_tokens)), actual[0][2].tolist())) == DOCS[0]["toks"]


def test_query_tokenizer_stems_counts_and_drops_unknown_terms(index_path):
    vocab = open_vocab(index_path)
    tokenize = bm25_query_tokenizer(index_path)

    actual = tokenize("Running, running CANCERS and unknownterm!")

    expected = {str(i): count for i, count in zip(vocab.ids(["run", "cancer"]).tolist(), [2.0, 1.0])}
    assert actual == expected
