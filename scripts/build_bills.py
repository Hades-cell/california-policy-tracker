
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from io import BytesIO

import pandas as pd
import requests

BASE_URL = (
    "https://huggingface.co/datasets/"
    "chrissoria/california-bills/resolve/main/data/"
)

SESSION = "2025-2026"
DATA_DIR = Path("data") / SESSION
SHARD_DIR = DATA_DIR / "member_votes"


def download_table(path):
    url = BASE_URL + path
    response = requests.get(url, timeout=180)
    response.raise_for_status()
    return pd.read_parquet(BytesIO(response.content))


def records_from_dataframe(df):
    df = df.astype(object).where(pd.notna(df), None)
    return df.to_dict(orient="records")


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, separators=(",", ":"))

    size_mb = Path(path).stat().st_size / (1024 * 1024)
    print(f"Saved {path} ({size_mb:.2f} MB)")

    if size_mb >= 90:
        raise ValueError(
            f"{path} is too large for safe GitHub storage."
        )


def get_shard(bill_id):
    return hashlib.sha256(
        str(bill_id).encode("utf-8")
    ).hexdigest()[:1]


def main():
    DATA_DIR.mkdir(exist_ok=True)
    SHARD_DIR.mkdir(exist_ok=True)

    print("Downloading bill records...")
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

    vote_columns = [
        "vote_id",
        "bill_id",
        "session",
        "date",
        "date_time",
        "chamber",
        "location_code",
        "location",
        "motion",
        "ayes",
        "noes",
        "not_voting",
        "result",
        "file_item"
    ]

    votes_df = votes_df[vote_columns].fillna("")
    votes = records_from_dataframe(votes_df)

    member_columns = [
        "vote_id",
        "bill_id",
        "legislator",
        "legislator_id",
        "vote"
    ]

    members_df = members_df[member_columns].fillna("")
    members = records_from_dataframe(members_df)

    print("Preparing vote files...")

    for vote in votes:
        vote["member_votes_shard"] = get_shard(
            vote["bill_id"]
        )

    save_json(
        DATA_DIR / "votes.json",
        {
            "session": SESSION,
            "votes": votes
        }
    )

    shards = {key: [] for key in "0123456789abcdef"}

    for member in members:
        shard = get_shard(member["bill_id"])
        shards[shard].append(member)

    for shard, records in shards.items():
        save_json(
            SHARD_DIR / f"{shard}.json",
            {
                "session": SESSION,
                "member_votes": records
            }
        )

    save_json(
        DATA_DIR / "bills.json",
        {
            "last_updated": datetime.now(
                timezone.utc
            ).isoformat(),
            "source": (
                "California Legislative Information via "
                "California Bills dataset"
            ),
            "license": "CC0 1.0",
            "session": SESSION,
            "bills": bills
        }
    )

    print(f"Successfully imported {len(bills)} bills.")
    print(f"Successfully imported {len(votes)} roll-call votes.")
    print(f"Successfully imported {len(members)} individual votes.")
    print("Vote data saved separately in 16 smaller files.")


if __name__ == "__main__":
    main()
