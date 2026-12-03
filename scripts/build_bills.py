
import json
from datetime import datetime, timezone
from io import BytesIO

import pandas as pd
import requests

SOURCE_URL = (
    "https://huggingface.co/datasets/"
    "chrissoria/california-bills/resolve/main/"
    "data/bills/2025-2026.parquet"
)

OUTPUT_FILE = "data/bills.json"

def main():
    print("Downloading California bill records...")

    response = requests.get(SOURCE_URL, timeout=180)
    response.raise_for_status()

    print("Reading bill records...")
    df = pd.read_parquet(BytesIO(response.content))

    columns = [
        "session",
        "bill_number",
        "bill_id",
        "title",
        "digest",
        "sponsor_name",
        "status",
        "url",
        "date",
        "last_action_date",
        "last_action",
        "current_committee",
        "origin_chamber"
    ]

    df = df[columns].fillna("")

    records = df.to_dict(orient="records")

    output = {
        "last_updated": datetime.now(timezone.utc).isoformat(),
        "source": "California Legislative Information via California Bills dataset",
        "license": "CC0 1.0",
        "session": "2025-2026",
        "bills": records
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)

    print(f"Successfully imported {len(records)} bills.")

if __name__ == "__main__":
    main()
