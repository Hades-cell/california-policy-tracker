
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

SESSIONS = ["2025-2026", "2027-2028"]


def download_table(path):
    url = BASE_URL + path
    response = requests.get(url, timeout=180)

    if response.status_code == 404:
        return None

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


def import_session(session):
    data_dir = Path("data") / session
    shard_dir = data_dir / "member_votes"

    print(f"\nChecking session {session}...")

    # Check all three source files before importing.
    source_paths = [
        f"bills/{session}.parquet",
        f"votes/{session}.parquet",
        f"member_votes/{session}.parquet",
        f"actions/{session}.parquet"
    ]

    tables = {}

    for path in source_paths:
        table = download_table(path)

        if table is None:
            source_name = path.split("/")[0]

            if source_name == "actions":
                print(f"Actions source not available: {path}")
                tables[source_name] = None
                continue

            print(f"Source not available: {path}")
            print(f"Skipping session {session}.")
            return

        tables[path.split("/")[0]] = table
            
    bills_df = tables["bills"]
    votes_df = tables["votes"]
    members_df = tables["member_votes"]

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

    actions_df = tables["actions"]

    if actions_df is not None:
        action_columns = [
            "bill_id",
            "session",
            "seq",
            "date",
            "action",
            "action_code",
            "action_status",
            "house",
            "location",
            "location_detail",
            "committee_code",
            "committee",
            "status_after"
        ]

        actions_df = actions_df[action_columns].fillna("")
        actions = records_from_dataframe(actions_df)
    else:
        actions = []
    
    data_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    print(f"Preparing vote files for {session}...")

    for vote in votes:
        vote["member_votes_shard"] = get_shard(
            vote["bill_id"]
        )

    save_json(
        data_dir / "votes.json",
        {
            "session": session,
            "votes": votes
        }
    )

    save_json(
        data_dir / "actions.json",
        {
            "session": session,
            "actions": actions
        }
    )

    shards = {key: [] for key in "0123456789abcdef"}

    for member in members:
        shard = get_shard(member["bill_id"])
        shards[shard].append(member)

    for shard, records in shards.items():
        save_json(
            shard_dir / f"{shard}.json",
            {
                "session": session,
                "member_votes": records
            }
        )

    save_json(
        data_dir / "bills.json",
        {
            "last_updated": datetime.now(
                timezone.utc
            ).isoformat(),
            "source": (
                "California Legislative Information via "
                "California Bills dataset"
            ),
            "license": "CC0 1.0",
            "session": session,
            "bills": bills
        }
    )

    print(f"Imported {len(bills)} bills for {session}.")
    print(f"Imported {len(votes)} roll-call votes.")
    print(f"Imported {len(members)} individual votes.")


def main():
    for session in SESSIONS:
        import_session(session)

    print("\nSession import process finished.")


if __name__ == "__main__":
    main()
