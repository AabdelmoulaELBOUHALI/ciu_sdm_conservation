# Season of the occurrence records

The models use records from all months, so they describe where each species
occurs over the whole year. This folder gives the seasonal composition of
those records. The article uses it in three places:

| Article | Value | Script |
|---|---|---|
| Methods, "Occurrence records" | Only 62 breeding-season records for the Black Redstart, below the minimum of 200 | `season_shares.py`, part 1 |
| Discussion | Winter presences of the Black Redstart at a mean bio2 of 11.4 °C, against 13.0 °C at the pseudo-absences | `bio2_by_season.py` |
| Limitations | Breeding-season shares: 6.5% (Black Redstart) and 39% (Common Redstart); winter share of the Black Redstart 72%; passage share of the Common Redstart 54% | `season_shares.py`, part 2 |

Seasons: breeding April–July, winter November–February, passage March and
August–October.

## Files

| File | Content |
|---|---|
| `analysed_records_gbif_ids.csv` | The cleaned records of step 1 with their GBIF identifier (`gbifID`) and dataset (`datasetKey`) |
| `months.json` | Month of observation of each record, retrieved from GBIF on 25 December 2026 |
| `fetch_months.py` | Retrieves `months.json` from the GBIF API |
| `season_shares.py` | Breeding-season counts (part 1) and season shares of the modelled presences (part 2) |
| `bio2_by_season.py` | Mean bio2 and bio9 by season and at the pseudo-absences |
| `season_utils.py` | Season definitions and file paths |

## Commands

```
python season/season_shares.py
python season/bio2_by_season.py
```

Both read only local files (this folder and `data/`) and take a few seconds.
`python season/fetch_months.py` downloads the months again and overwrites
`months.json`; records edited or deleted on GBIF since 25 December 2026 can
make the result differ slightly.

## Where the identifiers come from

The month of a record is obtained from GBIF through its identifier
(`gbifID`). The identifiers were obtained by repeating the GBIF query of step 1
(study area, `hasCoordinate=true`, `hasGeospatialIssue=false`) over all
matching records and matching each cleaned record of
`data/<species>_clean_occurrences.csv` on the seven fields saved in step 1
(species, longitude, latitude, year, basis of record, coordinate uncertainty,
institution code): first on all seven fields, then, for the records left, on
the five other fields with both coordinates within 5 × 10⁻⁶ degrees.

8,057 of the 8,142 cleaned records (99.0%) were matched (98.5–99.8% per
species), and 8,047 of them have a month on GBIF. The modelled presences in
`data/<species>_dataset.npz` are matched to these records by their
coordinates, rounded to five decimals.

## Expected output

`season_shares.py`, part 1 (cleaned records, before the outlier filter):

| Species | Cleaned (matched) | April–July |
|---|---|---|
| *Alectoris barbara* | 918 | 273 |
| *Bubulcus ibis* | 842 | 178 |
| *Oenanthe deserti* | 658 | 163 |
| *Oenanthe leucopyga* | 856 | 220 |
| *Oenanthe leucura* | 944 | 278 |
| *Oenanthe oenanthe* | 724 | 278 |
| *Phoenicurus moussieri* | 845 | 192 |
| *Phoenicurus ochruros* | 675 | 62 |
| *Phoenicurus phoenicurus* | 752 | 309 |
| *Upupa epops* | 843 | 282 |

`season_shares.py`, part 2 (modelled presences):

| Species | Presences | Matched | April–July | November–February | March, August–October |
|---|---|---|---|---|---|
| *Alectoris barbara* | 676 | 667 | 26.8% | 34.0% | 39.0% |
| *Bubulcus ibis* | 707 | 699 | 19.3% | 40.1% | 40.6% |
| *Oenanthe deserti* | 383 | 378 | 19.8% | 24.9% | 55.3% |
| *Oenanthe leucopyga* | 636 | 636 | 26.3% | 28.0% | 45.8% |
| *Oenanthe leucura* | 712 | 704 | 29.1% | 37.4% | 33.5% |
| *Oenanthe oenanthe* | 514 | 507 | 38.5% | 9.3% | 52.3% |
| *Phoenicurus moussieri* | 731 | 727 | 20.5% | 42.5% | 37.0% |
| *Phoenicurus ochruros* | 546 | 540 | 6.5% | 71.9% | 21.7% |
| *Phoenicurus phoenicurus* | 523 | 520 | 39.0% | 7.1% | 53.5% |
| *Upupa epops* | 674 | 664 | 29.2% | 17.6% | 53.2% |

`bio2_by_season.py` (°C):

| Species | Group | n | bio2 | bio9 |
|---|---|---|---|---|
| *Phoenicurus ochruros* | breeding | 35 | 12.45 | 22.3 |
| | winter | 388 | 11.40 | 23.5 |
| | passage | 117 | 12.32 | 23.3 |
| | pseudo-absences | 546 | 12.98 | 26.3 |
| *Phoenicurus phoenicurus* | breeding | 203 | 13.07 | 26.9 |
| | winter | 37 | 11.35 | 24.3 |
| | passage | 278 | 12.42 | 25.7 |
| | pseudo-absences | 523 | 13.06 | 25.9 |
| *Oenanthe oenanthe* | breeding | 195 | 13.12 | 24.6 |
| | winter | 47 | 13.54 | 27.6 |
| | passage | 265 | 13.08 | 25.5 |
| | pseudo-absences | 514 | 13.02 | 25.9 |

## Licence

The identifiers and months are GBIF data and remain under the licences of
their original publishers (see `LICENSE-DATA.md`); the scripts are under the
MIT License.
