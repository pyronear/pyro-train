"""Check the README emissions total built from the per-run S3 files."""

import importlib.util
import io
import json
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "update_emissions_total", ROOT / "scripts/update_emissions_total.py"
)
assert spec and spec.loader
total = importlib.util.module_from_spec(spec)
spec.loader.exec_module(total)

RUNS = [
    {"duration": 3600, "energy_consumed": 1.0, "emissions": 0.05},
    {"duration": 1800, "energy_consumed": 0.5, "emissions": 0.02},
]


def test_render_sums_all_runs():
    block = total.render(RUNS, date(2026, 12, 14))
    assert "| 2 | 1.5 h | 1.50 kWh | 0.07 kg |" in block
    assert "2026-12-14" in block


def test_replace_block_keeps_the_rest():
    text = f"intro\n{total.START}\nold\n{total.END}\noutro\n"
    new = total.replace_block(text, f"{total.START}\nnew\n{total.END}")
    assert new == f"intro\n{total.START}\nnew\n{total.END}\noutro\n"


def test_replace_block_fails_without_markers():
    with pytest.raises(ValueError):
        total.replace_block("no markers", "block")


def test_readme_has_the_markers():
    readme = (ROOT / "README.md").read_text()
    total.replace_block(readme, "block")


def test_read_runs_reads_every_json_under_the_prefix():
    with patch.object(total, "boto3") as boto3:
        s3 = boto3.client.return_value
        s3.get_paginator.return_value.paginate.return_value = [
            {"Contents": [{"Key": "emissions/a.json"}, {"Key": "emissions/x.txt"}]},
            {"Contents": [{"Key": "emissions/b.json"}]},
            {},
        ]
        s3.get_object.side_effect = lambda Bucket, Key: {
            "Body": io.BytesIO(json.dumps({"key": Key}).encode())
        }
        runs = total.read_runs("s3://bucket/emissions/")
    s3.get_paginator.return_value.paginate.assert_called_once_with(
        Bucket="bucket", Prefix="emissions/"
    )
    assert runs == [{"key": "emissions/a.json"}, {"key": "emissions/b.json"}]
