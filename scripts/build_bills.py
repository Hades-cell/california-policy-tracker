
import json
from datetime import datetime, timezone
from io import BytesIO

import pandas as pd
import requests

BASE_URL = (
    "https://huggingface.co/datasets/"
    "chrissoria/california-bills/resolve/main/data/"
)

SESSION = "2025-2026"
OUTPUT_FILE = "data/bills.json"


def download_table(path):
    url = BASE_URL + path
    response = requests.get(url, timeout=180)
    response.raise_for_status()
    return pd.read_parquet(BytesIO(response.content))


def records_from_dataframe(df):
    df = df.astype(object).where(pd.notna(df), None)
    return df.to_dict(orient="records")


def main():
    print("Downloading California bill records...")
    bills_df = download_table(f"bills/{SESSION}.parquet")

    bill_columns = [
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

    bills_df = bills_df[bill_columns].fillna("")
    bills = records_from_dataframe(bills_df)

    print("Downloading roll-call votes...")
    votes_df = download_table(f"votes/{SESSION}.parquet")

    print("Downloading individual legislator votes...")
    members_df = download_table(
        f"member_votes/{SESSION}.parquet"
    )

    member_columns = [
        "vote_id",
        "legislator",
        "legislator_id",
        "vote"
    ]

    members_df = members_df[member_columns].fillna("")

    member_groups = {}
    for record in records_from_dataframe(members_df):
        vote_id = record["vote_id"]
        member_groups.setdefault(vote_id, []).append(record)

    vote_records = records_from_dataframe(votes_df)

    votes_by_bill = {}

    for vote in vote_records:
        vote_id = vote["vote_id"]
        vote["member_votes"] = member_groups.get(vote_id, [])

        bill_id = vote["bill_id"]
        votes_by_bill.setdefault(bill_id, []).append(vote)

    for bill in bills:
        bill["votes"] = votes_by_bill.get(bill["bill_id"], [])

    output = {
        "last_updated": datetime.now(timezone.utc).isoformat(),
        "source": "California Legislative Information via California Bills dataset",
        "license": "CC0 1.0",
        "session": SESSION,
        "bills": bills
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)

    total_votes = sum(len(bill["votes"]) for bill in bills)

    print(f"Successfully imported {len(bills)} bills.")
    print(f"Successfully attached {total_votes} roll-call votes.")


if __name__ == "__main__":
    main()
