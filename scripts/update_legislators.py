
import json
import os
from pathlib import Path

import pandas as pd

DATA_URL = (
    "https://huggingface.co/datasets/chrissoria/"
    "california-bills/resolve/main/data/legislators/2025-2026.parquet"
)

OUTPUT_DIR = Path("data/legislators/2025-2026")

def main():
    print("Downloading California legislator data...")

    df = pd.read_parquet(DATA_URL)
    df = df[df["session"] == "2025-2026"].copy()

    required = {
        "session", "chamber", "district",
        "name", "party"
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing expected columns: {sorted(missing)}. "
            f"Available columns: {list(df.columns)}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for source_chamber, filename, output_chamber in [
        ("Assembly", "assembly.json", "Assembly"),
        ("Senate", "senate.json", "Senate")
    ]:
        subset = df[
            df["chamber"].astype(str).str.lower()
            == source_chamber.lower()
        ]

        legislators = []

        for _, row in subset.iterrows():
            person = {
                "id": str(row.get("legislator_id", row["name"])),
                "name": str(row["name"]),
                "party": str(row["party"]),
                "chamber": output_chamber,
                "district": int(row["district"]),
                "session": "2025-2026",
                "status": (
                    "Current" if bool(row.get("serving", False))
                    else "Former"
                )
            }

            legislators.append(person)

        output = {
            "session": "2025-2026",
            "chamber": output_chamber,
            "last_updated": None,
            "source": "Hugging Face - California Legislature dataset",
            "legislators": legislators
        }

        with open(OUTPUT_DIR / filename, "w", encoding="utf-8") as file:
            json.dump(output, file, indent=2, ensure_ascii=False)

        print(f"{output_chamber}: {len(legislators)} records")

if __name__ == "__main__":
    main()

