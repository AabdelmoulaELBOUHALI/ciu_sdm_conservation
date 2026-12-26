"""Retrieve the month of observation of each analysed record from GBIF.

The occurrence records were downloaded without their month (step 1). This
script queries the GBIF occurrence search API by record identifier (gbifID),
100 records per request, and saves the month of each record.

Usage:
  python season/fetch_months.py

Input:  season/analysed_records_gbif_ids.csv
Output: season/months.json  (gbifID -> month, or null if GBIF gives none)

The saved months.json is the file used for the article. Running this script
again overwrites it; records edited or deleted on GBIF since 25 December 2026
can make the new file differ slightly.
"""
import csv
import json
import sys
import time
import urllib.request

from season_utils import IDS_CSV, MONTHS_JSON

API = "https://api.gbif.org/v1/occurrence/search"
BATCH = 100


def main():
    with open(IDS_CSV, encoding="utf8") as f:
        ids = [r["gbifID"] for r in csv.DictReader(f) if r["gbifID"]]
    months = {}
    for k in range(0, len(ids), BATCH):
        query = "&".join("gbifId=" + i for i in ids[k:k + BATCH])
        url = f"{API}?{query}&limit={BATCH}"
        data = {"results": []}
        for _ in range(3):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    data = json.load(r)
                break
            except Exception as e:  # transient network errors
                print("retry", k, e, file=sys.stderr)
                time.sleep(3)
        for rec in data["results"]:
            months[str(rec["gbifID"])] = rec.get("month")
        time.sleep(0.5)
    with open(MONTHS_JSON, "w", encoding="utf8") as f:
        json.dump(months, f)
    n_month = sum(v is not None for v in months.values())
    print(f"{len(ids)} identifiers, {len(months)} returned, {n_month} with a month")


if __name__ == "__main__":
    main()
