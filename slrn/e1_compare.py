"""Emit paired E1a-2 exploratory summaries from run directories, one CSV row per fit."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

from .e1_ladder import SCHEDULES


def summary(directory):
    report = json.loads((directory / "report.json").read_text())

    def checked(name):
        data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != report["files"][name]:
            raise ValueError(f"{directory} {name} seal mismatch")
        return data

    plan = json.loads(checked("plan.json"))
    if plan["mode"] != "explore" or plan["schedule"] != report["schedule"]:
        raise ValueError("expected an E1a-2 exploratory fit")
    progress = list(map(json.loads, checked("progress.jsonl").splitlines()))
    monitor = [p for p in progress if p["phase"] == "monitor"][-1]
    held = [p for p in progress if p.get("hold")]
    row = {key: plan[key] for key in ("law", "arm", "seed", "schedule")}
    row.update(
        examples=report["train_examples"],
        flops=report["train_flops"],
        id_accuracy=monitor["accuracy"],
        id_first_op=monitor["first_op_accuracy"],
        id_stop1=monitor["first_step_stop"],
        plateau=report["plateau"],
        slope=report["id_slope_pp_per_check"],
        first90=report["first_id90_examples"],
        hold_miss=sum(p["hold_misses"] for p in held) / (len(held) * plan["size"])
        if held
        else None,
    )
    for depth in (1, 2, 4, 8):
        panels = [
            p
            for p in report["panels"].values()
            if p["depth"] == depth and p["kind"] == "ordinary" and not p["novel"]
        ]
        if sorted(p["k"] for p in panels) != [8, 16, 32, 64]:
            raise ValueError(f"{directory} incomplete familiar ladder")
        for metric in (
            "accuracy",
            "first_op_accuracy",
            "first_step_stop",
            "indexed_time",
            "path_only_accuracy",
            "joint",
        ):
            values = [p.get(metric) for p in panels]
            row[f"d{depth}_{metric}"] = None if all(v is None for v in values) else mean(values)
    match = (plan["source"], report["reference_600_data"], report["files"]["start.pt"])
    return row, match


def paired(directories):
    groups = {}
    for directory in directories:
        row, match = summary(directory)
        group = groups.setdefault((row["law"], row["arm"], row["seed"]), {})
        if row["schedule"] in group:
            raise ValueError(f"duplicate fit {directory}")
        group[row["schedule"]] = (row, match)
    for key, group in sorted(groups.items()):
        if "reference" not in group:
            raise ValueError(f"missing reference for {key}")
        ref, expected = group["reference"]
        for schedule in SCHEDULES:
            if schedule not in group:
                continue
            row, match = group[schedule]
            if match != expected or (
                schedule in ("curriculum", "anneal") and row["flops"] != ref["flops"]
            ):
                raise ValueError(f"unmatched fit {key} {schedule}")
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    rows = list(paired(parser.parse_args().directories))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
