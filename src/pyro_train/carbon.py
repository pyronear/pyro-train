"""Measure the energy and CO2 footprint of a run with CodeCarbon."""

import json
import logging
import os
import subprocess
from pathlib import Path

import boto3
from codecarbon import EmissionsTracker


def start_tracker(project_name: str) -> EmissionsTracker | None:
    """Start a tracker. Return None if CodeCarbon fails: never break a training."""
    try:
        tracker = EmissionsTracker(
            project_name=project_name,
            save_to_file=False,  # we write our own file next to the weights
            log_level="warning",
        )
        tracker.start()
        return tracker
    except Exception:
        logging.exception("CodeCarbon could not start, training is not measured")
        return None


def parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    """Split s3://bucket/some/prefix/ into ("bucket", "some/prefix/")."""
    bucket, _, prefix = s3_uri.removeprefix("s3://").partition("/")
    prefix = prefix.strip("/")
    return bucket, f"{prefix}/" if prefix else ""


def git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return None


def upload(data: dict, s3_uri: str) -> None:
    """Upload one run's emissions to S3, one file per run."""
    bucket, prefix = parse_s3_uri(s3_uri)
    key = f"{prefix}{data['timestamp']}_{data['run_id']}.json"
    boto3.client("s3").put_object(
        Bucket=bucket, Key=key, Body=json.dumps(data, default=str)
    )
    logging.info(f"Emissions uploaded to s3://{bucket}/{key}")


def stop_and_save(
    tracker: EmissionsTracker | None, save_dir: Path, status: str = "ok"
) -> None:
    """Stop the tracker, write emissions.json in save_dir and upload it to
    EMISSIONS_S3_URI when set, so every run (failed, local, search) is counted."""
    if tracker is None:
        return
    try:
        tracker.stop()
        data = dict(tracker.final_emissions_data.values)
        # drop the location: the file is shared with the weights (privacy)
        for key in ("latitude", "longitude"):
            data.pop(key, None)
        data.update(
            status=status,
            git_sha=git_sha(),
            ci=bool(os.environ.get("CI")),
            dataset_source=os.environ.get("DATASET_SOURCE", "hf"),
        )
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "emissions.json").write_text(
            json.dumps(data, indent=2, default=str)
        )
        logging.info(
            f"Energy: {data['energy_consumed']:.4f} kWh, "
            f"CO2: {data['emissions']:.4f} kg"
        )
    except Exception:
        logging.exception("CodeCarbon could not save the emissions")
        return

    s3_uri = os.environ.get("EMISSIONS_S3_URI")
    if not s3_uri:
        logging.info("EMISSIONS_S3_URI is not set, emissions are not uploaded")
        return
    try:
        upload(data, s3_uri)
    except Exception:
        logging.exception("Could not upload the emissions to S3")
