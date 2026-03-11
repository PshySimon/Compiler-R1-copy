#!/usr/bin/env python3
"""Verify that LLVM IR files referenced by CSV files exist under llvmir_datasets."""

import argparse
import os
import sys

import pandas as pd


DEFAULT_CSVS = [
    "examples/data_preprocess/Experiment_1_2.csv",
    "examples/data_preprocess/Experiment_3.csv",
    "examples/data_preprocess/val-cbench.csv",
    "examples/data_preprocess/val-blas.csv",
    "examples/data_preprocess/val-chstone.csv",
    "examples/data_preprocess/val-mibench.csv",
    "examples/data_preprocess/val-npb.csv",
    "examples/data_preprocess/val-opencv.csv",
    "examples/data_preprocess/val-tensorflow.csv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check whether all CSV Filename entries exist under the given llvmir_datasets directory."
        )
    )
    parser.add_argument(
        "--ir-dir",
        default="examples/data_preprocess/llvmir_datasets",
        help="Base directory of LLVM IR files.",
    )
    parser.add_argument(
        "--csv",
        nargs="+",
        default=DEFAULT_CSVS,
        help="CSV files to validate.",
    )
    parser.add_argument(
        "--max-show",
        type=int,
        default=20,
        help="Maximum number of missing entries to print.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    ir_dir = os.path.abspath(args.ir_dir)
    if not os.path.isdir(ir_dir):
        print(f"[ERROR] IR directory not found: {ir_dir}")
        return 2

    missing = []
    total_rows = 0

    for csv_path in args.csv:
        csv_abs = os.path.abspath(csv_path)
        if not os.path.isfile(csv_abs):
            print(f"[WARN] CSV not found, skip: {csv_abs}")
            continue

        df = pd.read_csv(csv_abs, usecols=["Filename"])
        total_rows += len(df)

        for rel in df["Filename"].astype(str):
            file_abs = os.path.join(ir_dir, rel)
            if not os.path.exists(file_abs):
                missing.append((csv_path, rel))

    print(f"IR dir: {ir_dir}")
    print(f"Checked rows: {total_rows}")
    print(f"Missing files: {len(missing)}")

    if missing:
        show_n = min(args.max_show, len(missing))
        print(f"Show first {show_n} missing entries:")
        for csv_path, rel in missing[:show_n]:
            print(f"  - [{csv_path}] {rel}")
        return 1

    print("All referenced IR files are present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
