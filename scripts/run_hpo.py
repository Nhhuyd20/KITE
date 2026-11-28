"""Select KITE hyperparameters on validation and evaluate selected checkpoints.

The default six candidates form the revision grid. Pass a JSON file with
--grid to use a different grid, and use --dry_run to list the candidate fits.
"""
import argparse
import csv
import itertools
import json
import math
import os
from pathlib import Path
import re
import shlex
from statistics import mean, stdev
import subprocess
import sys
import tempfile


GRID = {"lr": [1e-5, 3e-5, 5e-5], "dropout": [0.0, 0.1]}
BASE_ARGS = ("config", "model_path", "dataset", "data_path", "dataset_type", "metric")
FLAG_OPTIONS = {"no_norm_label", "use_llrd", "use_l2sp", "use_flag", "use_reinit"}
NUMERIC_OPTIONS = {
    "batch_size", "n_epochs", "n_threads", "seed", "lr", "weight_decay",
    "dropout", "n_predictor_layers", "d_predictor_hidden", "flag_m",
    "flag_step_size", "llrd_decay_coef", "l2sp_weight", "reinit_n_layers",
}


def load_grid(path):
    grid = GRID if path is None else json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(grid, dict) or not grid:
        raise ValueError("The grid must be a nonempty JSON object of parameter lists.")
    for key, values in grid.items():
        if key not in FLAG_OPTIONS | NUMERIC_OPTIONS or not isinstance(values, list) or not values:
            raise ValueError("Unknown parameter or empty grid list: {}".format(key))
        if key in FLAG_OPTIONS:
            valid = all(type(value) is bool for value in values)
        else:
            valid = all(type(value) in (float, int) and math.isfinite(value) for value in values)
        if not valid or len(set(values)) != len(values):
            raise ValueError("Invalid or duplicate grid values for {}.".format(key))
    return grid


def fit_command(finetune, args, extra, split, hyperparameters):
    command = [sys.executable, str(finetune)]
    for key in BASE_ARGS:
        command += ["--" + key, getattr(args, key)]
    command += ["--split", split] + extra
    for key, value in hyperparameters.items():
        if key not in FLAG_OPTIONS:
            command += ["--" + key, str(value)]
        elif value:
            command.append("--" + key)
    return command


def run_score(command, label):
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        raise RuntimeError("Fine-tuning exited with status {}:\n{}".format(result.returncode, result.stdout[-3600:]))
    matches = re.findall(r"^{}:\s*([0-9.eE+-]+)[ \t]*$".format(label), result.stdout, re.MULTILINE)
    if len(matches) != 1 or not math.isfinite(float(matches[0])):
        raise RuntimeError("Expected one finite {} score:\n{}".format(label, result.stdout[-3600:]))
    return float(matches[0])


def write_results(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=str(path.parent),
                                     prefix="." + path.name, delete=False) as output:
        temporary = Path(output.name)
        try:
            writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            output.flush()
            os.replace(str(temporary), str(path))
        finally:
            if temporary.exists():
                temporary.unlink()


def search(args, grid, extra):
    grid_keys = list(grid)
    candidates = [dict(zip(grid_keys, values)) for values in itertools.product(*grid.values())]
    count = len(candidates) * len(args.splits)
    print("{} configurations, {} splits, {} validation fits. Selection: {}.".format(
        len(candidates), len(args.splits), count, args.selection), flush=True)
    if args.dry_run:
        for split in args.splits:
            for candidate in candidates:
                print("  {} {}".format(split, candidate))
        return

    select = min if args.mode == "min" else max
    rows_by_split = {}
    with tempfile.TemporaryDirectory(prefix="kite-hpo-") as workspace:
        for split_idx, split in enumerate(args.splits):
            rows, best = [], None
            for index, candidate in enumerate(candidates):
                checkpoint = Path(workspace) / "split{}-candidate{}.pth".format(split_idx, index)
                command = fit_command(args.finetune, args, extra, split, candidate)
                val = run_score(command + ["--validation_only", "--checkpoint_out", str(checkpoint)], "Validation")
                if not checkpoint.is_file():
                    raise RuntimeError("Validation fit did not save its checkpoint: {}".format(checkpoint))
                row = dict(candidate, split=split, val=val, selected=False, test=None,
                           checkpoint=checkpoint, command=command)
                rows.append(row)
                if args.selection == "per-split":
                    active = row if best is None else select((best, row), key=lambda item: item["val"])
                    if best is not None:
                        discarded = row if active is best else best
                        discarded["checkpoint"].unlink()
                    best = active
                print("  {} candidate {}/{} validation={:.7g}".format(
                    split, index + 1, len(candidates), val), flush=True)
            rows_by_split[split] = rows

        if args.selection == "shared":
            index = select(range(len(candidates)), key=lambda i: mean(
                rows[i]["val"] for rows in rows_by_split.values()))
            winners = [rows_by_split[split][index] for split in args.splits]
        else:
            winners = [select(rows_by_split[split], key=lambda row: row["val"]) for split in args.splits]

        # All selection is complete before opening any held-out test split.
        for winner in winners:
            winner["selected"] = True
            winner["test"] = run_score(
                winner["command"] + ["--evaluate_checkpoint", str(winner["checkpoint"])], "Test")
            print("Selected {}: validation={:.7g}, test={:.7g}".format(
                winner["split"], winner["val"], winner["test"]), flush=True)

        write_results(args.log_csv, (row for rows in rows_by_split.values() for row in rows),
                      ["split"] + grid_keys + ["val", "selected", "test"])

    tests = [winner["test"] for winner in winners]
    sd = " ± {:.6g} (sample SD)".format(stdev(tests)) if len(tests) > 1 else ""
    print("Held-out {}: {:.6g}{} across {} splits. Saved {}.".format(
        args.metric, mean(tests), sd, len(tests), args.log_csv))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finetune", type=Path, default=Path(__file__).with_name("finetune.py"))
    parser.add_argument("--splits", nargs="+", required=True)
    parser.add_argument("--selection", choices=("per-split", "shared"), default="per-split",
                        help="Predeclare whether to choose separate or shared hyperparameters.")
    parser.add_argument("--mode", choices=("max", "min"), help="Optional validation direction.")
    parser.add_argument("--grid", type=Path, help="JSON object mapping options to candidate lists.")
    parser.add_argument("--extra", default="", help="Fixed fine-tune options, e.g. '--n_epochs 50'.")
    parser.add_argument("--log_csv", type=Path, default=Path("hpo_results.csv"))
    parser.add_argument("--dry_run", action="store_true")
    for key in BASE_ARGS:
        parser.add_argument("--" + key, default="base" if key == "config" else None,
                            required=key != "config")
    args = parser.parse_args()
    direction = "min" if args.metric in ("rmse", "mae") else "max"
    if args.mode is not None and args.mode != direction:
        parser.error("{} uses validation mode {}.".format(args.metric, direction))
    args.mode = direction
    if len(set(args.splits)) != len(args.splits):
        parser.error("Each split must be listed once.")
    try:
        grid = load_grid(args.grid)
        extra = shlex.split(args.extra)
        reserved = set(BASE_ARGS) | set(grid) | {
            "split", "validation_only", "checkpoint_out", "evaluate_checkpoint", "output_file", "output_dir",
        }
        if any(option.startswith("--") and option[2:].split("=", 1)[0] in reserved for option in extra):
            raise ValueError("--extra must not override managed training or output arguments.")
        if not args.finetune.is_file():
            raise ValueError("Fine-tuning script not found: {}".format(args.finetune))
        search(args, grid, extra)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, "HPO failed: {}\n".format(error))


if __name__ == "__main__":
    main()
