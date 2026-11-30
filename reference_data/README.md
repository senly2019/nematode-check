# Reference data

Human reference annotations behind the quantitative table of the manuscript. Nothing here is
produced by the detector — that is the whole point.

**Current headline experiment** — `experiment/` holds the three-arm verdict study
(`auto.csv`, `interactive.csv`, `manual.csv`, manual = gold standard). Score it with
`python tools/evaluate.py arms`; format and templates are described in
`experiment/README.md`. Those files are still being assembled from the scoring sheets.

**Legacy benchmark** — the files below predate the three-arm study and describe the earlier
27-frame detection benchmark:

```
reference_data/
  README.md              this file
  experiment/            three-arm verdict study: auto / interactive / manual (+ templates)
  annotation_protocol.md how the legacy references were produced
  boxes/                 27 files, one per reference frame: x y w h (top-left, pixels)
  verdicts.csv           628 animals: image,cx,cy,alive
```

## Provenance

- Recording: batch `260116`, three dishes (`B1`, `C2`, `D3`), nine dish-days each (2026-02-02 …
  2026-02-11), one reference frame per dish-day — the frame the tool freezes, i.e. the one with
  the most detections (`BaseFrame`).
- Verdicts were decided by a human reading the full recording (`.avi`) of the day and watching
  whether each animal moved; they were written against the automatic boxes of the proposed rule
  (method C). The box coordinates therefore come from the detector, the `alive` column does not.
- Source of truth for this folder: `Result_ByFourMethods/M-Checked/*.txt` (status + normalised
  box, one line per animal). Regenerate with:

```bat
python tools\export_reference.py --src Result_ByFourMethods --out reference_data
```

- Images are **not** redistributed (they belong to the institute). File names in `boxes/` are the
  dataset frame names, e.g. `260116_B1_0063_20260116_165138.txt` matches
  `<dataset root>\2026-01-16\260116_B1_0063_20260116_165138.jpg`.

## Reproducing Table 1

`tools/export_reference.py` also writes the per-method predictions (`reference_data/predictions/pred_A|B|C.csv`).
With the reference above, the three rows of Table 1 are obtained by:

```bat
python tools\evaluate.py viability --pred reference_data\predictions\pred_A.csv --gt reference_data\verdicts.csv --out eval_results\viability_A.csv
python tools\evaluate.py viability --pred reference_data\predictions\pred_B.csv --gt reference_data\verdicts.csv --out eval_results\viability_B.csv
python tools\evaluate.py viability --pred reference_data\predictions\pred_C.csv --gt reference_data\verdicts.csv --out eval_results\viability_C.csv
```

Expected (centre match radius 25 px): A 0.965 accuracy / 0.522 alive recall, B 0.935 / 0.109,
C 0.987 / 0.957 recall, precision 0.880, kappa 0.910, 5 unmatched predictions and 1 unmatched
reference animal. Any change in these numbers means the reference or the parameters moved — fix
the reference, not the reported numbers.

## Detection boxes

`boxes/` is what `tools/evaluate.py detect` compares against:

```bat
python tools\evaluate.py detect --data <dataset root> --gt-dir reference_data\boxes
```

## Licensing

The annotations (box coordinates and verdicts) are released under CC BY 4.0. The recordings
contain no personal data and stay with the institute.

