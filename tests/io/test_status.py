import json

import pytest

from edgar.io.status import atomic_write_text, read_status, write_status


def test_write_status_round_trips_progress_fields_and_preserves_start_time(tmp_path):
    write_status(
        tmp_path,
        state="running",
        n_gens=4,
        current_gen=2,
        started_at=123.5,
        current_stage="score (3/8)",
        last_metrics={"best_loss": 0.25},
    )

    status = read_status(tmp_path)
    assert status == {
        "state": "running",
        "current_gen": 2,
        "current_stage": "score (3/8)",
        "n_gens": 4,
        "started_at": 123.5,
        "updated_at": status["updated_at"],
        "error": None,
        "last_metrics": {"best_loss": 0.25},
    }
    assert status["updated_at"] > 0


@pytest.mark.parametrize("contents", [None, "not valid json"])
def test_read_status_returns_none_for_missing_or_corrupt_status(tmp_path, contents):
    if contents is not None:
        (tmp_path / "status.json").write_text(contents)

    assert read_status(tmp_path) is None


def test_atomic_write_text_replaces_existing_contents_and_creates_parent(tmp_path):
    target = tmp_path / "nested" / "run.log"
    target.parent.mkdir()
    target.write_text("old contents")

    atomic_write_text(target, "complete new contents")

    assert target.read_text() == "complete new contents"
    assert sorted(path.name for path in target.parent.iterdir()) == ["run.log"]


def test_write_status_serializes_json_with_expected_types(tmp_path):
    write_status(tmp_path, state="complete", n_gens="3")

    payload = json.loads((tmp_path / "status.json").read_text())
    assert payload["n_gens"] == 3
    assert isinstance(payload["started_at"], float)
    assert payload["state"] == "complete"
