"""Diurnal temperature range at the presences of each season.

For the Black Redstart, the Common Redstart and the Northern Wheatear, gives
the mean of bio2 (mean diurnal temperature range) and bio9 (mean temperature of
the driest quarter), in degrees Celsius, at the modelled presences of each
season and at the pseudo-absences (Discussion). Values are the unscaled
predictors of the modelling data sets.

Usage:
  python season/bio2_by_season.py

Inputs: season/analysed_records_gbif_ids.csv, season/months.json,
        data/<species>_dataset.npz
"""
import os
from collections import defaultdict

import numpy as np

from season_utils import DATA_DIR, coord_key, load_records, season

SPECIES = ["Phoenicurus ochruros", "Phoenicurus phoenicurus", "Oenanthe oenanthe"]


def main():
    records = load_records()
    for sp in SPECIES:
        lut = {coord_key(r["longitude"], r["latitude"]): r["month"]
               for r in records if r["species"] == sp}
        d = np.load(os.path.join(DATA_DIR, sp.replace(" ", "_") + "_dataset.npz"),
                    allow_pickle=True)
        names = list(d["feature_names"])
        X, y = d["X_unscaled"], d["y"]
        bio2, bio9 = X[:, names.index("bio2")], X[:, names.index("bio9")]
        groups = defaultdict(list)
        for k in np.where(y == 1)[0]:
            key = coord_key(d["coords_lon"][k], d["coords_lat"][k])
            groups[season(lut.get(key))].append(k)
        print(sp)
        for s in ("breeding", "winter", "passage"):
            ix = np.array(groups[s])
            print(f"  {s:15s} n={len(ix):4d}  bio2={bio2[ix].mean():5.2f}  bio9={bio9[ix].mean():5.1f}")
        ix = np.where(y == 0)[0]
        print(f"  pseudo-absences n={len(ix):4d}  bio2={bio2[ix].mean():5.2f}  bio9={bio9[ix].mean():5.1f}")


if __name__ == "__main__":
    main()
