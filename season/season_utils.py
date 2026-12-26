"""Shared definitions for the season analysis.

Seasons follow the Moroccan calendar of the study species:
  breeding  April-July
  winter    November-February
  passage   March and August-October
"""
import csv
import json
import os

SEASON_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SEASON_DIR)
DATA_DIR = os.path.join(REPO_DIR, "data")
IDS_CSV = os.path.join(SEASON_DIR, "analysed_records_gbif_ids.csv")
MONTHS_JSON = os.path.join(SEASON_DIR, "months.json")


def season(month):
    """Season of a calendar month (1-12), or 'none' if the month is unknown."""
    if month is None:
        return "none"
    if month in (4, 5, 6, 7):
        return "breeding"
    if month in (11, 12, 1, 2):
        return "winter"
    return "passage"


def load_records(ids_csv=IDS_CSV, months_json=MONTHS_JSON):
    """Analysed records with their GBIF identifier and month of observation."""
    with open(months_json, encoding="utf8") as f:
        months = json.load(f)
    with open(ids_csv, encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["month"] = months.get(r["gbifID"])
    return rows


def coord_key(lon, lat):
    """Key used to match a modelled presence to a GBIF record (5 decimals)."""
    return round(float(lon), 5), round(float(lat), 5)
