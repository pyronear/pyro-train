import json
from unittest.mock import MagicMock

from pyro_train.carbon import stop_and_save


def _tracker(values: dict) -> MagicMock:
    tracker = MagicMock()
    tracker.final_emissions_data.values = values
    return tracker


def test_stop_and_save_writes_json_without_location(tmp_path):
    tracker = _tracker(
        {
            "energy_consumed": 0.5,
            "emissions": 0.1,
            "latitude": 43.1,
            "longitude": 5.9,
        }
    )
    stop_and_save(tracker, tmp_path)
    tracker.stop.assert_called_once()
    data = json.loads((tmp_path / "emissions.json").read_text())
    assert data["emissions"] == 0.1
    assert "latitude" not in data
    assert "longitude" not in data


def test_stop_and_save_without_tracker_does_nothing(tmp_path):
    stop_and_save(None, tmp_path)
    assert not (tmp_path / "emissions.json").exists()


def test_stop_and_save_never_raises(tmp_path):
    tracker = MagicMock()
    tracker.stop.side_effect = RuntimeError("boom")
    stop_and_save(tracker, tmp_path)  # must not raise
    assert not (tmp_path / "emissions.json").exists()