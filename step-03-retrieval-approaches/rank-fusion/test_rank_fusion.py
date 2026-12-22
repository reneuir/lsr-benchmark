import gzip
from contextlib import nullcontext
from pathlib import Path

import pytest
import yaml

import rank_fusion
from rank_fusion import load_common_runs, read_run_file


def _write_run(run_dir: Path, lines: list[str]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    content = "\n".join(lines) + ("\n" if lines else "")
    with gzip.open(run_dir / "run.txt.gz", "wt", encoding="utf-8") as f:
        f.write(content)
    return run_dir


def test_read_run_file_parses_gzipped_trec_run_and_skips_blank_lines(tmp_path):
    run_dir = _write_run(
        tmp_path / "run1",
        [
            "q1 Q0 d1 1 2.5 method",
            "",
            "q1 Q0 d2 2 1.25 method",
            "   ",
            "q2 Q0 d3 1 0.75 method",
        ],
    )

    parsed = read_run_file(run_dir / "run.txt.gz")

    assert set(parsed.keys()) == {"q1", "q2"}
    assert parsed["q1"] == pytest.approx({"d1": 2.5, "d2": 1.25})
    assert parsed["q2"] == pytest.approx({"d3": 0.75})


def test_load_common_runs_keeps_only_queries_present_in_all_runs(tmp_path):
    run1 = _write_run(
        tmp_path / "run1",
        [
            "q1 Q0 d1 1 3.0 m1",
            "q2 Q0 d1 1 2.0 m1",
            "q2 Q0 d2 2 1.0 m1",
        ],
    )
    run2 = _write_run(
        tmp_path / "run2",
        [
            "q2 Q0 d2 1 4.0 m2",
            "q2 Q0 d3 2 1.5 m2",
            "q3 Q0 d1 1 5.0 m2",
        ],
    )

    runs = load_common_runs([run1, run2])

    assert len(runs) == 2
    assert set(runs[0].to_dict().keys()) == {"q2"}
    assert set(runs[1].to_dict().keys()) == {"q2"}
    assert runs[0].to_dict()["q2"] == pytest.approx({"d1": 2.0, "d2": 1.0})
    assert runs[1].to_dict()["q2"] == pytest.approx({"d2": 4.0, "d3": 1.5})


def test_load_common_runs_intersects_across_three_runs(tmp_path):
    run1 = _write_run(
        tmp_path / "run1",
        [
            "q1 Q0 d1 1 1.0 m1",
            "q2 Q0 d1 1 2.0 m1",
            "q3 Q0 d1 1 3.0 m1",
        ],
    )
    run2 = _write_run(
        tmp_path / "run2",
        [
            "q2 Q0 d2 1 2.5 m2",
            "q3 Q0 d2 1 3.5 m2",
            "q4 Q0 d2 1 4.5 m2",
        ],
    )
    run3 = _write_run(
        tmp_path / "run3",
        [
            "q1 Q0 d3 1 1.2 m3",
            "q3 Q0 d3 1 3.2 m3",
            "q4 Q0 d3 1 4.2 m3",
        ],
    )

    runs = load_common_runs([run1, run2, run3])

    assert len(runs) == 3
    for run in runs:
        assert set(run.to_dict().keys()) == {"q3"}
    assert runs[0].to_dict()["q3"] == pytest.approx({"d1": 3.0})
    assert runs[1].to_dict()["q3"] == pytest.approx({"d2": 3.5})
    assert runs[2].to_dict()["q3"] == pytest.approx({"d3": 3.2})


def test_load_common_runs_preserves_all_queries_when_runs_match(tmp_path):
    run1 = _write_run(
        tmp_path / "run1",
        [
            "q1 Q0 d1 1 2.0 m1",
            "q2 Q0 d2 1 1.5 m1",
        ],
    )
    run2 = _write_run(
        tmp_path / "run2",
        [
            "q1 Q0 d3 1 4.0 m2",
            "q2 Q0 d1 1 0.5 m2",
        ],
    )

    runs = load_common_runs([run1, run2])

    assert set(runs[0].to_dict().keys()) == {"q1", "q2"}
    assert set(runs[1].to_dict().keys()) == {"q1", "q2"}
    assert runs[0].to_dict()["q1"] == pytest.approx({"d1": 2.0})
    assert runs[0].to_dict()["q2"] == pytest.approx({"d2": 1.5})
    assert runs[1].to_dict()["q1"] == pytest.approx({"d3": 4.0})
    assert runs[1].to_dict()["q2"] == pytest.approx({"d1": 0.5})


def test_load_common_runs_raises_when_no_common_queries_exist(tmp_path):
    run1 = _write_run(tmp_path / "run1", ["q1 Q0 d1 1 1.0 m1"])
    run2 = _write_run(tmp_path / "run2", ["q2 Q0 d1 1 1.0 m2"])

    with pytest.raises(ValueError, match="No common queries"):
        load_common_runs([run1, run2])


def test_load_common_runs_raises_when_a_run_is_empty(tmp_path):
    run1 = _write_run(tmp_path / "run1", ["q1 Q0 d1 1 1.0 m1"])
    run2 = _write_run(tmp_path / "run2", [])

    with pytest.raises(ValueError, match="No common queries"):
        load_common_runs([run1, run2])


def test_main_fuses_only_common_queries_into_trec_run(monkeypatch, tmp_path):
    run1 = _write_run(
        tmp_path / "run1",
        [
            "q1 Q0 d1 1 5.0 m1",
            "q2 Q0 d1 1 2.0 m1",
            "q2 Q0 d2 2 1.0 m1",
        ],
    )
    run2 = _write_run(
        tmp_path / "run2",
        [
            "q2 Q0 d1 1 3.0 m2",
            "q2 Q0 d2 2 1.0 m2",
            "q3 Q0 d3 1 4.0 m2",
        ],
    )
    output_dir = tmp_path / "output"

    def fake_tracking(*, export_file_path, **_kwargs):
        metadata = {
            "actor": {"team": "reneuir-baselines"},
            "data": {"test collection": {"name": "tiny-example"}},
            "resources": {
                "cpu": {"energy used system": "1.0 J"},
                "gpu": {"energy used system": "null J"},
                "ram": {"energy used system": "1.0 J"},
                "runtime": {"wallclock": "1.0 s"},
            },
        }
        with Path(export_file_path).open("w", encoding="utf-8") as f:
            yaml.safe_dump(metadata, f, sort_keys=False)
        return nullcontext()

    monkeypatch.setattr(rank_fusion, "tracking", fake_tracking)

    rank_fusion.main.callback(
        run_paths=(run1, run2),
        norm="min-max",
        method="sum",
        output=output_dir,
    )

    fused = read_run_file(output_dir / "run.txt.gz")
    assert set(fused.keys()) == {"q2"}
    assert set(fused["q2"].keys()) == {"d1", "d2"}
    assert fused["q2"]["d1"] > fused["q2"]["d2"]
