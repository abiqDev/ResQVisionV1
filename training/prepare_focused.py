"""Select the requested real collision recordings and supporting normal traffic."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from training.prepare_full import split_for


COLLISION_FOLDERS = {"collision_with_motorcycle", "head_on_collision", "rear_collision", "side_collision"}


def prepare(source: Path, output: Path):
    with source.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = [row for row in reader if Path(row["path"]).parent.name in COLLISION_FOLDERS | {"real_videos", "negative_samples"}]
    if not rows or not fields:
        raise ValueError("The full manifest does not contain the requested real videos.")
    for row in rows:
        # Repartition by source rather than by individual recording. This allows
        # training on more of the real corpus while retaining independent footage.
        group = row["source_group"]
        row["split"] = "train" if group == "real:ygTLvXB2H_o" else split_for(group)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Focused dataset: {len(rows)} unique recordings", flush=True)
    print(dict(Counter((Path(row["path"]).parent.name, row["split"]) for row in rows)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
