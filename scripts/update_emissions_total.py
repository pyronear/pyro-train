"""Sum the emissions of every recorded training and write the total in the README.

Each training uploads one JSON to EMISSIONS_S3_URI (see pyro_train.carbon). The
total is always recomputed from all of them, never added to the README value,
so parallel runs cannot double count and the next run catches up on any missed
one. On any S3 or file error the script fails and the README is left unchanged.
"""

import argparse
import json
import logging
from datetime import date
from pathlib import Path

import boto3

from pyro_train.carbon import parse_s3_uri

START = "<!-- emissions:start -->"
END = "<!-- emissions:end -->"


def read_runs(s3_uri: str) -> list[dict]:
    bucket, prefix = parse_s3_uri(s3_uri)
    s3 = boto3.client("s3")
    runs = []
    for page in s3.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=prefix
    ):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".json"):
                body = s3.get_object(Bucket=bucket, Key=obj["Key"])["Body"].read()
                runs.append(json.loads(body))
    return runs


def render(runs: list[dict], today: date) -> str:
    hours = sum(run["duration"] for run in runs) / 3600
    kwh = sum(run["energy_consumed"] for run in runs)
    kg = sum(run["emissions"] for run in runs)
    return "\n".join(
        [
            START,
            "| Trainings | Training time | Energy | CO2 |",
            "| --- | --- | --- | --- |",
            f"| {len(runs)} | {hours:.1f} h | {kwh:.2f} kWh | {kg:.2f} kg |",
            "",
            f"_All recorded trainings (CI, local, failed, hyperparameter search), as of {today.isoformat()}._",
            END,
        ]
    )


def replace_block(text: str, block: str) -> str:
    start = text.index(START)
    end = text.index(END, start) + len(END)
    return text[:start] + block + text[end:]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s3-uri", required=True, help="e.g. s3://bucket/emissions/")
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    args = parser.parse_args()

    runs = read_runs(args.s3_uri)
    block = render(runs, date.today())
    args.readme.write_text(replace_block(args.readme.read_text(), block))
    logging.info(f"Emissions total updated from {len(runs)} runs")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
