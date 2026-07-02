"""
Combine the final borrow and supply feature panels into one 82-column dataset.

The supply panel already contains every shared field and all supply-specific
targets/features. The only borrow-only field is `xmkt_apr_dev`, which is joined
from the corresponding borrow panel after verifying identical row counts and
hour values.

Outputs:
    data/combined_features/{train,validate,test}/{market_id}.csv

Paths are resolved relative to the repository root, so execution does not
depend on the current working directory or virtual-environment location.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
DATA_DIR = PROJECT_DIR / "data"
BORROW_DIR = DATA_DIR / "borrow_features"
SUPPLY_DIR = DATA_DIR / "supply_features"
OUTPUT_DIR = DATA_DIR / "combined_features"

SPLITS = ("train", "validate", "test")
BORROW_ONLY_COLUMN = "xmkt_apr_dev"


def combine_panel(borrow_path: Path, supply_path: Path, output_path: Path) -> tuple[int, int]:
    """Combine CSV text without parsing/reserializing floating-point fields."""
    with borrow_path.open(newline="") as borrow_file:
        borrow_rows = list(csv.reader(borrow_file))
    with supply_path.open(newline="") as supply_file:
        supply_rows = list(csv.reader(supply_file))

    if len(borrow_rows) != len(supply_rows):
        raise ValueError(
            f"Row-count mismatch for {borrow_path.name}: "
            f"borrow={len(borrow_rows) - 1}, supply={len(supply_rows) - 1}"
        )

    borrow_header = borrow_rows[0]
    supply_header = supply_rows[0]
    borrow_hour_idx = borrow_header.index("hour")
    supply_hour_idx = supply_header.index("hour")
    borrow_value_idx = borrow_header.index(BORROW_ONLY_COLUMN)

    if BORROW_ONLY_COLUMN in supply_header:
        raise ValueError(f"{BORROW_ONLY_COLUMN} unexpectedly exists in supply panel")
    insert_at = supply_header.index("xmkt_supply_apy_dev")
    combined_header = supply_header.copy()
    combined_header.insert(insert_at, BORROW_ONLY_COLUMN)
    if len(combined_header) != 82 or len(set(combined_header)) != 82:
        raise ValueError(
            f"Expected 82 unique columns, found {len(combined_header)} "
            f"({len(set(combined_header))} unique)"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as output_file:
        writer = csv.writer(output_file, lineterminator="\n")
        writer.writerow(combined_header)
        for row_number, (borrow_row, supply_row) in enumerate(
            zip(borrow_rows[1:], supply_rows[1:]),
            start=2,
        ):
            if borrow_row[borrow_hour_idx] != supply_row[supply_hour_idx]:
                raise ValueError(
                    f"Hour alignment mismatch for {borrow_path.name}, CSV row {row_number}"
                )
            combined_row = supply_row.copy()
            combined_row.insert(insert_at, borrow_row[borrow_value_idx])
            writer.writerow(combined_row)

    return len(supply_rows) - 1, len(combined_header)


def main() -> None:
    reports = []
    for split in SPLITS:
        borrow_split = BORROW_DIR / split
        supply_split = SUPPLY_DIR / split
        output_split = OUTPUT_DIR / split
        output_split.mkdir(parents=True, exist_ok=True)

        supply_files = sorted(supply_split.glob("0x*.csv"))
        if not supply_files:
            raise FileNotFoundError(f"No supply panels found in {supply_split}")

        for supply_path in supply_files:
            borrow_path = borrow_split / supply_path.name
            if not borrow_path.exists():
                raise FileNotFoundError(borrow_path)

            rows, columns = combine_panel(
                borrow_path,
                supply_path,
                output_split / supply_path.name,
            )
            reports.append(
                {
                    "split": split,
                    "market_id": supply_path.stem,
                    "rows": rows,
                    "columns": columns,
                }
            )
            print(f"{split:8} {supply_path.stem[:10]}: {rows:,} × 82")

    report = pd.DataFrame(reports)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUTPUT_DIR / "MANIFEST.csv", index=False)

    columns = pd.read_csv(next((OUTPUT_DIR / "train").glob("0x*.csv")), nrows=0).columns
    (OUTPUT_DIR / "COLUMNS.txt").write_text("\n".join(columns) + "\n")
    print(f"\nWrote {len(report)} unified panels to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
