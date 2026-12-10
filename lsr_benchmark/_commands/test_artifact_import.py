import pytest
import yaml

from . import _artifact as module
from ._artifact import import_artifact


@pytest.fixture
def fake_export(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr("lsr_benchmark._commands._artifact_embeddings.load_ir_dataset", lambda dataset_id: None)

    def fake_download(reference):
        calls.append(reference)
        raise RuntimeError("stop after download")

    monkeypatch.setattr(module, "download_artifact", fake_download)
    return calls


def _finished_import(output, **configuration):
    output.mkdir()
    (output / "artifact-import.yml").write_text(yaml.safe_dump(configuration))


def test_same_configuration_is_a_noop(fake_export, tmp_path):
    output = tmp_path / "out"
    _finished_import(output, documents="a/b", queries="d", only_matching_docs=False)

    assert import_artifact("a/b", "d", output) == output
    assert fake_export == []


def test_different_configuration_needs_force(fake_export, tmp_path):
    output = tmp_path / "out"
    _finished_import(output, documents="a/b", queries="d", only_matching_docs=False)

    with pytest.raises(ValueError, match="--force"):
        import_artifact("a/b", "d", output, only_matching_docs=True)
    with pytest.raises(RuntimeError):
        import_artifact("a/b", "d", output, only_matching_docs=True, force=True)
    assert fake_export == ["a/b"]


def test_non_empty_foreign_directory_is_not_overwritten(fake_export, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "x").write_text("x")

    with pytest.raises(ValueError, match="not empty"):
        import_artifact("a/b", "d", tmp_path / "out")


def test_unknown_dataset_fails_before_download(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        import_artifact("a/b", "no/such-dataset", tmp_path / "out")
