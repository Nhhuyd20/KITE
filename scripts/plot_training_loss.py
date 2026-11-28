"""Plot training and validation loss from a CSV history or legacy NumPy files."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np


def load_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        valid_key = "valid_loss" if "valid_loss" in fields else "val_loss"
        if not {"epoch", "train_loss", valid_key} <= fields:
            raise ValueError("The loss CSV requires epoch, train_loss and valid_loss (or val_loss).")
        values = [(int(row["epoch"]), float(row["train_loss"]), float(row[valid_key])) for row in reader]
    if not values:
        raise ValueError("The loss CSV is empty.")
    return zip(*values)


def load_numpy(train_path, val_path):
    train = np.load(str(train_path), allow_pickle=False)
    valid = np.load(str(val_path), allow_pickle=False)
    if train.ndim != 1 or valid.ndim != 1:
        raise ValueError("Legacy loss histories must be one-dimensional NumPy arrays.")
    count = min(len(train), len(valid))
    if len(train) != len(valid):
        print("The histories have different lengths. Plotting the first {} epochs.".format(count),
              file=sys.stderr)
    return range(1, count + 1), train[:count], valid[:count]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result_dir", type=Path, default=Path("."))
    parser.add_argument("--loss_csv", type=Path, help="Path to a loss_history.csv file.")
    parser.add_argument("--train_loss_file", help="Legacy filename relative to --result_dir.")
    parser.add_argument("--val_loss_file", help="Legacy filename relative to --result_dir.")
    parser.add_argument("--output", type=Path, help="Save the plot to this file.")
    args = parser.parse_args()
    if args.loss_csv and (args.train_loss_file or args.val_loss_file):
        parser.error("Choose a CSV history or legacy NumPy filenames.")

    try:
        default_csv = args.result_dir / "loss_history.csv"
        if args.loss_csv or (default_csv.is_file() and not (args.train_loss_file or args.val_loss_file)):
            epochs, train, valid = load_csv(args.loss_csv or default_csv)
        else:
            epochs, train, valid = load_numpy(
                args.result_dir / (args.train_loss_file or "train_losses_base.npy"),
                args.result_dir / (args.val_loss_file or "val_losses_base.npy"),
            )
        if len(epochs) == 0 or not np.isfinite(train).all() or not np.isfinite(valid).all():
            raise ValueError("The loss histories require finite values and at least one epoch.")

        import matplotlib
        if args.output:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
        ax.plot(epochs, train, label="Training", color="#205982")
        ax.plot(epochs, valid, label="Validation", color="#a64b29", linestyle="--")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Average loss")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(args.output), dpi=180)
            print("Saved {}".format(args.output))
        else:
            plt.show()
        plt.close(fig)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, "Plot failed: {}\n".format(error))


if __name__ == "__main__":
    main()
