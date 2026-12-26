"""Seasonal composition of the occurrence records of each species.

Part 1 counts the breeding-season records (April-July) among the cleaned
records, the stage at which the minimum of 200 presences per species applies
(Methods, "Occurrence records").

Part 2 gives the share of the modelled presences (after the outlier filter)
from the breeding season, winter and the passage months (Limitations).
Presences are matched to GBIF records by their coordinates.

Usage:
  python season/season_shares.py

Inputs: season/analysed_records_gbif_ids.csv, season/months.json,
        data/<species>_dataset.npz
"""
import os
from collections import Counter, defaultdict

import numpy as np

from season_utils import DATA_DIR, coord_key, load_records, season


def main():
    records = load_records()
    by_species = defaultdict(list)
    for r in records:
        by_species[r["species"]].append(r)
    species = sorted(by_species)

    print("Part 1. Breeding-season records among the cleaned records")
    print(f"{'species':26s} {'cleaned (matched)':>17s} {'Apr-Jul':>8s}")
    for sp in species:
        rows = by_species[sp]
        n_breeding = sum(season(r["month"]) == "breeding" for r in rows)
        print(f"{sp:26s} {len(rows):17d} {n_breeding:8d}")

    print("\nPart 2. Share of the modelled presences by season")
    print(f"{'species':26s} {'presences':>9s} {'matched':>7s} {'Apr-Jul':>8s} "
          f"{'Nov-Feb':>8s} {'Mar,Aug-Oct':>11s} {'no month':>8s}")
    for sp in species:
        lut = defaultdict(list)
        for r in by_species[sp]:
            lut[coord_key(r["longitude"], r["latitude"])].append(r["month"])
        d = np.load(os.path.join(DATA_DIR, sp.replace(" ", "_") + "_dataset.npz"),
                    allow_pickle=True)
        pres = d["y"] == 1
        counts = Counter()
        matched = 0
        for lon, lat in zip(d["coords_lon"][pres], d["coords_lat"][pres]):
            months = lut.get(coord_key(lon, lat))
            if months:
                matched += 1
                counts[season(months[0])] += 1
        share = {s: 100 * counts[s] / matched for s in ("breeding", "winter", "passage")}
        print(f"{sp:26s} {int(pres.sum()):9d} {matched:7d} {share['breeding']:7.1f}% "
              f"{share['winter']:7.1f}% {share['passage']:10.1f}% {counts['none']:8d}")


if __name__ == "__main__":
    main()
