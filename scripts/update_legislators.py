
import json
from pathlib import Path

import pandas as pd

SESSION = "2027-2028"

DATA_URL = (
    "https://huggingface.co/datasets/chrissoria/"
    f"california-bills/resolve/main/data/legislators/{SESSION}.parquet"
)

OUTPUT_DIR = Path(f"data/legislators/{SESSION}")


def main():
    print(f"Downloading California legislator data for {SESSION}...")

    df = pd.read_parquet(DATA_URL)
    df = df[df["session"] == SESSION].copy()

    required = {
        "session", "chamber", "district",
        "name", "party", "serving"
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
                "district": (
                    None if pd.isna(row["district"])
                    else int(row["district"])
                ),
                "session": SESSION,
"serving_in_session": SESSION == "2027-2028",
"first_elected": None
            }

            legislators.append(person)

        output = {
            "session": SESSION,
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
