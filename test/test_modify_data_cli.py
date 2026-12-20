import io
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from lsr_benchmark._commands._modify_data import (
    DuplicateBehaviour,
    load_and_merge_embeddings,
    perform_quantization,
    prefix_json,
)


def test_load_and_merge_embeddings(tmp_path):
    path1 = tmp_path / "run1"
    path1.mkdir()
    np.savez_compressed(
        path1 / "test.npz", data=np.array([0.1, 0.2]), indices=np.array([0, 1]), indptr=np.array([0, 2])
    )
    mask1 = np.array([True])

    path2 = tmp_path / "run2"
    path2.mkdir()
    np.savez_compressed(
        path2 / "test.npz", data=np.array([0.3, 0.4, 0.5]), indices=np.array([0, 1, 2]), indptr=np.array([0, 3])
    )
    mask2 = np.array([True])

    merged = load_and_merge_embeddings([path1, path2], "test.npz", keep_masks=[mask1, mask2])

    assert np.array_equal(merged["data"], np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
    assert np.array_equal(merged["indices"], np.array([0, 1, 0, 1, 2]))
    assert np.array_equal(merged["indptr"], np.array([0, 2, 5]))


def test_load_and_merge_embeddings_with_skips(tmp_path):
    path1 = tmp_path / "run1"
    path1.mkdir()
    np.savez_compressed(
        path1 / "test.npz",
        data=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        indices=np.array([0, 0, 1, 0, 1, 2]),
        indptr=np.array([0, 1, 3, 6]),
    )

    mask1 = np.array([True, False, True])

    merged = load_and_merge_embeddings([path1], "test.npz", keep_masks=[mask1])

    assert np.array_equal(merged["data"], np.array([0.1, 0.4, 0.5, 0.6]))
    assert np.array_equal(merged["indices"], np.array([0, 0, 1, 2]))
    assert np.array_equal(merged["indptr"], np.array([0, 1, 4]))


def test_prefix_json_prefix_behaviour():
    input_data = '{"qid": "1", "text": "hello"}\n\n{"qid": "2", "text": "world"}\n'
    infile = io.StringIO(input_data)
    outfile = io.StringIO()
    seen_ids = set()

    prefix_json(infile, outfile, DuplicateBehaviour.PREFIX, "qid", seen_ids, "d1")

    outfile.seek(0)
    lines = outfile.readlines()

    assert len(lines) == 2  # empty line should be ignored
    assert json.loads(lines[0]) == {"qid": "d1-1", "text": "hello"}
    assert json.loads(lines[1]) == {"qid": "d1-2", "text": "world"}


def test_prefix_json_skip_behaviour():
    input_data = '{"qid": "1", "text": "hello"}\n{"qid": "1", "text": "hello"}\n{"qid": "2", "text": "world"}\n'
    infile = io.StringIO(input_data)
    outfile = io.StringIO()
    seen_ids = set()

    prefix_json(infile, outfile, DuplicateBehaviour.SKIP, "qid", seen_ids, "d1")

    outfile.seek(0)
    lines = outfile.readlines()

    assert len(lines) == 2
    assert json.loads(lines[0]) == {"qid": "1", "text": "hello"}
    assert json.loads(lines[1]) == {"qid": "2", "text": "world"}
    assert seen_ids == {"1", "2"}


def test_prefix_json_fail_behaviour():
    input_data = '{"qid": "1", "text": "hello"}\n{"qid": "1", "text": "hello"}\n'
    infile = io.StringIO(input_data)
    outfile = io.StringIO()
    seen_ids = set()

    with pytest.raises(ValueError, match="Duplicate qid '1' found while joining datasets."):
        prefix_json(infile, outfile, DuplicateBehaviour.FAIL, "qid", seen_ids, "d1")


def create_mock_embedding_dir(
    base_path: Path,
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    query_data: np.ndarray | None = None,
) -> None:
    for emb_type in ["doc", "query"]:
        dir_path = base_path / emb_type
        dir_path.mkdir(parents=True)

        emb_data = query_data if (emb_type == "query" and query_data is not None) else data
        np.savez_compressed(dir_path / f"{emb_type}-embeddings.npz", data=emb_data, indices=indices, indptr=indptr)

        with open(dir_path / f"{emb_type}-ids.txt", "w") as f:
            f.write("id1\nid2\n")

        with open(dir_path / f"{emb_type}-ir-metadata.yml", "w") as f:
            yaml.dump({"data": {"test collection": {}}}, f)


def test_perform_quantization_basic_precisions(tmp_path):
    emb_path = tmp_path / "input"
    tira_dir = tmp_path / "tira"

    data = np.array([-2.5, 0.0, 1.5, 3.0], dtype=np.float32)
    indices = np.array([0, 1, 0, 1])
    indptr = np.array([0, 2, 4])
    create_mock_embedding_dir(emb_path, data, indices, indptr)

    # Binary
    out_bin = perform_quantization(emb_path, "binary", None, False, "test-ds", "emb-model", str(tira_dir))
    with np.load(out_bin / "doc" / "doc-embeddings.npz") as npz:
        assert np.array_equal(npz["data"], np.array([-1, -1, 1, 1], dtype=np.int8))

    # Ternary
    out_ter = perform_quantization(emb_path, "ternary", None, False, "test-ds", "emb-model", str(tira_dir))
    with np.load(out_ter / "doc" / "doc-embeddings.npz") as npz:
        assert np.array_equal(npz["data"], np.array([-1, 0, 1, 1], dtype=np.int8))

    # FP16
    out_fp = perform_quantization(emb_path, "fp16", None, False, "test-ds", "emb-model", str(tira_dir))
    with np.load(out_fp / "doc" / "doc-embeddings.npz") as npz:
        assert npz["data"].dtype == np.float16
        assert np.allclose(npz["data"], data.astype(np.float16))

    # Metadata
    with open(out_bin / "doc" / "doc-ir-metadata.yml", "r") as f:
        meta = yaml.safe_load(f)
        assert meta["data"]["test collection"]["quantization"] == "binary"


def test_perform_quantization_8bit_scaling(tmp_path):
    emb_path = tmp_path / "input_8bit"
    tira_dir = tmp_path / "tira"

    # Global doc max |x| = 254.0 (99.9th percentile is exact 254.0) -> scale = 254.0 / 127.0 = 2.0
    doc_data = np.array([-254.0, 0.0, -126.0, 64.0, 128.0, 254.0], dtype=np.float32)
    query_data = np.array([-500.0, 0.0, 64.0, 500.0, -2.0, 2.0], dtype=np.float32)
    indices = np.array([0, 1, 0, 1, 0, 1])
    indptr = np.array([0, 2, 4, 6])
    create_mock_embedding_dir(emb_path, doc_data, indices, indptr, query_data=query_data)

    # Default: document quantized symmetrically around 0; queries left unquantized
    out_int8 = perform_quantization(emb_path, "int8", None, False, "test-ds-3", "emb-model", str(tira_dir))
    assert out_int8.parent.name == "test-ds-3-int8"
    with np.load(out_int8 / "doc" / "doc-embeddings.npz") as npz:
        assert npz["data"].dtype == np.int8
        assert np.array_equal(npz["data"], np.array([-127, 0, -63, 32, 64, 127], dtype=np.int8))
    with np.load(out_int8 / "query" / "query-embeddings.npz") as npz:
        assert npz["data"].dtype == np.float32
        assert np.array_equal(npz["data"], query_data)
    with open(out_int8 / "doc" / "doc-ir-metadata.yml", "r") as f:
        doc_meta = yaml.safe_load(f)
        assert doc_meta["data"]["test collection"]["quantization"] == "int8"
        assert doc_meta["data"]["test collection"]["quantization range"] == 99.9
    with open(out_int8 / "query" / "query-ir-metadata.yml", "r") as f:
        query_meta = yaml.safe_load(f)
        assert "quantization" not in query_meta["data"]["test collection"]

    # With quantize_queries=True: queries reuse document scale=2.0 and clip to [-127, 127]
    out_int8_q = perform_quantization(
        emb_path, "int8", None, False, "test-ds-3", "emb-model", str(tira_dir), quantize_queries=True
    )
    assert out_int8_q.parent.name == "test-ds-3-int8-quantized_queries"
    with np.load(out_int8_q / "doc" / "doc-embeddings.npz") as npz:
        assert npz["data"].dtype == np.int8
        assert np.array_equal(npz["data"], np.array([-127, 0, -63, 32, 64, 127], dtype=np.int8))
    with np.load(out_int8_q / "query" / "query-embeddings.npz") as npz:
        assert npz["data"].dtype == np.int8
        assert np.array_equal(npz["data"], np.array([-127, 0, 32, 127, -1, 1], dtype=np.int8))
    with open(out_int8_q / "query" / "query-ir-metadata.yml", "r") as f:
        query_meta_q = yaml.safe_load(f)
        assert query_meta_q["data"]["test collection"]["quantization"] == "int8"
        assert query_meta_q["data"]["test collection"]["quantization range"] == 99.9


def test_perform_quantization_int8_custom_range(tmp_path):
    emb_path = tmp_path / "input_outlier"
    tira_dir = tmp_path / "tira"

    data = np.array([0.0, 127.0, 127.0, 1270.0], dtype=np.float32)
    indices = np.array([0, 1, 0, 1])
    indptr = np.array([0, 2, 4])
    create_mock_embedding_dir(emb_path, data, indices, indptr)

    # quant_range=100 uses exact max (1270.0 -> scale=10.0)
    out_100 = perform_quantization(emb_path, "int8", 100, False, "test-ds-outlier", "emb-model", str(tira_dir))
    assert out_100.parent.name == "test-ds-outlier-int8-100"
    with np.load(out_100 / "doc" / "doc-embeddings.npz") as npz:
        assert npz["data"].dtype == np.int8
        assert np.array_equal(npz["data"], np.array([0, 13, 13, 127], dtype=np.int8))
    with open(out_100 / "doc" / "doc-ir-metadata.yml", "r") as f:
        meta_100 = yaml.safe_load(f)
        assert meta_100["data"]["test collection"]["quantization range"] == 100.0

    # quant_range=50 uses 50th percentile (127.0 -> scale=1.0), clipping the 1270.0 outlier
    out_50 = perform_quantization(emb_path, "int8", 50, False, "test-ds-outlier", "emb-model", str(tira_dir))
    assert out_50.parent.name == "test-ds-outlier-int8-50"
    with np.load(out_50 / "doc" / "doc-embeddings.npz") as npz:
        assert npz["data"].dtype == np.int8
        assert np.array_equal(npz["data"], np.array([0, 127, 127, 127], dtype=np.int8))
    with open(out_50 / "doc" / "doc-ir-metadata.yml", "r") as f:
        meta_50 = yaml.safe_load(f)
        assert meta_50["data"]["test collection"]["quantization range"] == 50.0


@pytest.mark.parametrize("precision", ["binary", "ternary", "int8", "fp16"])
def test_perfrom_quantization_keep_dtype(tmp_path, precision):
    emb_path = tmp_path / "input"
    tira_dir = tmp_path / "tira"

    dtype = np.float32
    data = np.array([-2.5, 0.0, 1.5, 3.0], dtype=dtype)
    indices = np.array([0, 1, 0, 1])
    indptr = np.array([0, 2, 4])
    create_mock_embedding_dir(emb_path, data, indices, indptr)

    out = perform_quantization(emb_path, precision, None, True, "test-ds", "emb-model", str(tira_dir))
    with np.load(out / "doc" / "doc-embeddings.npz") as npz:
        assert npz["data"].dtype == dtype
