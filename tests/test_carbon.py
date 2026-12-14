import json
from unittest.mock import MagicMock, patch

import pytest

from pyro_train.carbon import parse_s3_uri, start_tracker, stop_and_save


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


def test_start_tracker_returns_none_when_codecarbon_fails():
    with patch("pyro_train.carbon.EmissionsTracker", side_effect=RuntimeError("boom")):
        assert start_tracker("run") is None


def test_start_tracker_returns_none_when_start_fails():
    with patch("pyro_train.carbon.EmissionsTracker") as tracker_cls:
        tracker_cls.return_value.start.side_effect = RuntimeError("boom")
        assert start_tracker("run") is None


def test_start_tracker_returns_the_started_tracker():
    with patch("pyro_train.carbon.EmissionsTracker") as tracker_cls:
        tracker = start_tracker("run")
    tracker_cls.return_value.start.assert_called_once()
    assert tracker is tracker_cls.return_value


RUN = {
    "energy_consumed": 0.5,
    "emissions": 0.1,
    "timestamp": "2026-12-14T10:00:00",
    "run_id": "abc",
}


def test_stop_and_save_adds_run_metadata(tmp_path, monkeypatch):
    monkeypatch.delenv("EMISSIONS_S3_URI", raising=False)
    monkeypatch.setenv("CI", "true")
    monkeypatch.setenv("DATASET_SOURCE", "dvc")
    stop_and_save(_tracker(RUN), tmp_path, status="failed")
    data = json.loads((tmp_path / "emissions.json").read_text())
    assert data["status"] == "failed"
    assert data["ci"] is True
    assert data["dataset_source"] == "dvc"
    assert "git_sha" in data


def test_stop_and_save_uploads_one_file_per_run(tmp_path, monkeypatch):
    monkeypatch.setenv("EMISSIONS_S3_URI", "s3://bucket/emissions")
    with patch("pyro_train.carbon.boto3") as boto3:
        stop_and_save(_tracker(RUN), tmp_path)
    put = boto3.client.return_value.put_object
    put.assert_called_once()
    assert put.call_args.kwargs["Bucket"] == "bucket"
    assert put.call_args.kwargs["Key"] == "emissions/2026-12-14T10:00:00_abc.json"
    assert json.loads(put.call_args.kwargs["Body"])["status"] == "ok"


def test_stop_and_save_skips_upload_without_uri(tmp_path, monkeypatch):
    monkeypatch.delenv("EMISSIONS_S3_URI", raising=False)
    with patch("pyro_train.carbon.boto3") as boto3:
        stop_and_save(_tracker(RUN), tmp_path)
    boto3.client.assert_not_called()


def test_stop_and_save_survives_upload_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("EMISSIONS_S3_URI", "s3://bucket/emissions/")
    with patch("pyro_train.carbon.boto3") as boto3:
        boto3.client.return_value.put_object.side_effect = RuntimeError("no creds")
        stop_and_save(_tracker(RUN), tmp_path)  # must not raise
    assert (tmp_path / "emissions.json").exists()


def test_parse_s3_uri():
    assert parse_s3_uri("s3://b/emissions/") == ("b", "emissions/")
    assert parse_s3_uri("s3://b/emissions") == ("b", "emissions/")
    assert parse_s3_uri("s3://b") == ("b", "")


def test_train_failure_is_recorded_and_raised(tmp_path):
    from pyro_train.model.yolo import train as train_module

    model = MagicMock()
    model.train.side_effect = RuntimeError("cuda oom")
    data_yaml = tmp_path / "data.yaml"
    data_yaml.touch()
    with (
        patch.object(train_module, "install_camera_robustness_augmentations"),
        patch.object(train_module, "start_tracker"),
        patch.object(train_module, "stop_and_save") as save,
    ):
        with pytest.raises(RuntimeError, match="cuda oom"):
            train_module.train(model, data_yaml, {}, project=str(tmp_path))
    assert save.call_args.args[2] == "failed"
