# D6 subset — three dish-days of the plate used in the article

Plate **D6** was recorded on 19 days between 2026-11-04 and 2026-11-27 at 2 frames per second.
Five days inside that window (2026-11-05, 11-08, 11-15, 11-22, 11-26) carry no recording, because
the acquisition was not started by hand on those days; they are missing observations, not days
without live animals, and the analysis simply has no rows for them.
This folder keeps three of the recorded days, unchanged apart from being copied out of the archive:

| folder | frames | animals detected (alive / dead) | role in the article |
|---|---|---|---|
| `2026-11-04` | 50 | 33 (30 / 3) | first day, crowded plate |
| `2026-11-16` | 110 | 22 (8 / 14) | the day the sampling cap of 101 frames starts to bite |
| `2026-11-27` | 154 | 19 (0 / 19) | last day, no animal alive |

Each folder is a flat sequence of `.jpg` frames in acquisition order (file name suffix `_00001`,
`_00002`, …). That is the layout the application expects:

```
python -m py_reviewer demo_data\D6_subset
```

then pick the dish-day in the project tree, or open one folder at a time with *Add recordings*.

Reproducing the numbers in the article needs the detector shipped in `Assets/Weights/`
(`y11n-e10.onnx`, one class, 640 px, confidence 0.5, NMS IoU 0.25, crop padding 4 px, box
expansion 8 %, at most 101 frames per dish-day).

The full dataset — all 19 recorded dish-days, 2054 frames and the 19 original recordings — is
archived on Zenodo: <https://doi.org/10.5281/zenodo.24684501> (concept DOI
`10.5281/zenodo.24684500`).
