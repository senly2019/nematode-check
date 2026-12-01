# Nematode Viability Review

An interactive desktop tool for reviewing and curating automated *C. elegans* viability
scoring in time-lapse recordings. A YOLO detector finds the animals; a deterministic
template-matching / heat-map rule scores each one as alive or dead. Because that rule can
be wrong on ambiguous animals, the tool puts the operator in the loop:

1. choose a dataset folder, parameters and the analysis range (start/end date, plus all dishes,
   a whole column such as A1–F1, or an explicit list);
2. stage 1 is automatic — "Auto-analyse everything in the range" detects on the sampled frames (the
   frame with the most detections becomes the reference frame) and classifies viability, dish-day by
   dish-day, until the whole analysis range is done; it runs unattended, keeps several dish-days in
   flight at once (parallel dish-days, 1–8, default 2 — the batch is bound by frame decoding, so 8 workers
are slower than 2 on the same disk — about 40 MB of memory per
   worker), and can be cancelled;
3. stage 2 is the operator's — set each plate's initial count, delete false boxes, draw missed
   animals, split boxes holding several touching worms; a verdict is re-run about half a second
   after the last change only when "Judge immediately after an edit" is enabled (off by
   default), otherwise press "Re-classify now" when the edits are done;
4. play the raw frame sequence to double-check movement, override any verdict by hand, and
   export CSV, label files, annotated images, two YOLO datasets (`yolo_dataset/elegans`: one class,
   id 0, for detection; `yolo_dataset/viability`: class 0 live / 1 dead, for classification) and a
   one SQLite database per batch (`Elegans-<batch>.db`, `ElegansMainTable` schema);
5. narrow the summary, the statistics and every export to a date window and one or more dishes
   ("analysis scope", set in 'Dataset and output' and mirrored on the summary tab; it is saved with
   the project and also bounds *Auto-analyse all*), and correct the survival
   counts against each plate's initial count — **the count defaults to the live count of the first
   day** of that plate (so day one reads 100 %) and stays editable. The correction is a
   shape-constrained estimate rather than smoothing: detection can only miss an animal, so every
   reading is a lower bound, and the survival function must not increase. Under those assumptions
   each phase of the curve is repaired with the smallest admissible change (see
   `docs/methodology_survival_correction.md`): the stable phase is the **least non-increasing
   majorant** of the measurements capped at the seeded count, the middle phase keeps measured values
   and bridges a trough exposed by a later, higher reading with a monotone straight line, and the
   dying phase is the **least non-increasing minorant** (peaks clipped). Next to the table the same series is
   drawn as one daily-total curve for the whole
   selection (pooled rate or summed live count, with the measured values as a dashed overlay), so a
   whole cohort's trend is readable at a glance. The chart also switches to *Total by dish column*:
   each dish column (A1, B1, C1 … share column 1) is summed separately and drawn as its own coloured
   curve with a legend, while *All dishes pooled* stays the default. Above the plot three reference
   dates — *robust phase ends*, *middle date*, *late phase starts* — are saved with the project and
   split the curve into the three segments of a nematode survival curve (low-mortality plateau,
   Gompertz increase, late-life plateau; Gompertz 1825, Carey et al. 1992).

Every numeric or boolean setting on the parameter panel is remembered between launches.
"Save parameters…" writes the current configuration to a small JSON preset
(`nematode_params.json` by default) and "Load parameters…" restores it, so a tuned setup can
be reused on another machine or kept as a fixed protocol.

The interface is bilingual (English / Simplified Chinese), follows the system locale on
first launch, and remembers the choice.

A folder that holds only recordings needs no preprocessing: if a date folder contains `.avi`
(also `.mp4` / `.mkv`) and no images, *Scan dataset* first lifts frames at 2 frames per second
into a folder named after the day (`2026-11-04`) and names them `BN_PN_index_YYYYMMDD_HHMMSS.jpg`
as usual. Folders that already contain images are left alone, so a second scan writes nothing new.
Recordings handed over by someone else are filed the same way while their name carries a day;
when it carries none (`plate A run1.avi`), their frames are pooled into an `undated` folder and
reviewed as one plate, dish ID `P1` — one plate, one dish-day, frame numbers continuing across
the recordings, so the review flow works unchanged.

![Main window](py_reviewer/screenshot.png)

![Frame playback](py_reviewer/screenshot_playback.png)

## Quick start (Windows, CPU only)

```bat
pip install -r requirements-lock.txt
run_reviewer.bat                       :: or: python -m py_reviewer demo_data
python -m pytest -q                    :: 298 tests, ~3 s, no window
```

`demo_data/` contains two dish-days (A1, B1) of the original recording, so the first launch
needs no external data: with the 28.5 MB alternative weights A1 yields 34 animals (32 live /
2 dead) and B1 26 live animals, against 28 and 23 with the default 10.6 MB weights.
The weights picker lists everything in `Assets/Weights/` and keeps the ones you chose elsewhere:
`…` opens a file dialog for any `.onnx` on disk, the file name and full path appear as a tooltip,
and the choice is remembered after a restart. Inference runs on CPU through ONNX Runtime — no GPU,
no network service, no database server.

### The plate used in the article

`demo_data/D6_subset/` holds three of the nineteen dish-days of plate D6 discussed in the
accompanying SoftwareX article — the first day (`2026-11-04`, 50 frames, 30 animals alive),
the middle day (`2026-11-16`, 110 frames) and the last day (`2026-11-27`, 154 frames, no animal
alive). Each day is one folder of `.jpg` frames in acquisition order, which is exactly what
`python -m py_reviewer demo_data\D6_subset` expects. Together they cover the whole range of the
curve: a crowded plate, a half-depleted plate, and an empty one.

The full nineteen dish-days (2054 frames plus the 19 original recordings, 2.12 GB) and the exported
tables of the automatic run are archived as a research dataset: Zenodo
[10.5281/zenodo.24684501](https://doi.org/10.5281/zenodo.24684501) (concept DOI
`10.5281/zenodo.24684500`). The archive is one ZIP per dish-day plus one ZIP with the CSV / SQLite /
project exports; unzip the days you need into `<root>/<YYYY-MM-DD>/` and open that folder.


## Reproducing the results of the SoftwareX paper

The released version is v1.0.3, archived at
[10.5281/zenodo.24684061](https://doi.org/10.5281/zenodo.24684061) (concept DOI
`10.5281/zenodo.24682374`). Environment: Python 3.12 on Linux x86-64 or Windows x64, CPU only,
dependencies pinned in `requirements.txt` (PyQt6 6.12.1, ONNX Runtime 1.30.0, NumPy 2.5.3,
OpenCV 5.1.0.95, Pillow 13.0.0):

```bat
python -m pip install -r requirements.txt
```

Two detection weights ship in `Assets/Weights/`; the pipeline selects one by name (`--model`),
and the default is `best.onnx`.

The application is a Qt desktop tool, so the reported run is driven headlessly. `run_capsule.py`
uses the same engine, scans a dataset root, detects and classifies every plate-day and writes the
summary table:

```bat
python run_capsule.py --root demo_data/D6_subset --max-frames 101 --out capsule_output
type capsule_output\per_plate_day.csv
```

`QT_QPA_PLATFORM=offscreen` is set by the script itself, so no display is required. Verified
output on the three-day subset (CPU, about 50 s):

```
[1/3] D6 2026-11-04: 33 boxes, live 29, dead 4, frames 50
[2/3] D6 2026-11-16: 22 boxes, live 8, dead 14, frames 101
[3/3] D6 2026-11-27: 19 boxes, live 0, dead 19, frames 101
```

The numbers of Table 2 and Fig. 2 come from the nineteen plate-days of plate D6; the subset covers
the first, the middle and the last of them, so `--max-frames 101` reproduces the detection and
scoring of those three days, and the remaining sixteen days are in the Zenodo dataset
(`D6_review_outputs.zip` holds their exported tables). The per-plate-day CSV carries the measured
live count (`Alive`), the corrected count used for the curve (`AliveCorrected`) and the reason for
each correction (`CorrectionMethod`).

The test suite runs in the same environment:

```bat
python -m pip install -r requirements-lock.txt
python -m pytest tests -q
```

## Shipping a source-protected build (optional)

The published package keeps `py_ablation/` as readable Python, because SoftwareX asks a reviewer
to reproduce the numbers. When the tool goes to third parties instead, the algorithm layer can be
compiled into native extensions, which hides the detection, classification and correction code
while leaving the GUI and the data formats unchanged:

```bat
pip install cython setuptools
python tools/build_cython.py build_ext --build-lib build_cython --build-temp _cy_tmp --compiler=mingw32
python tools/build_release.py --out release/nematode-review-1.0.0-cython --force --zip --cython
```

`--cython` replaces `py_ablation/*.py` with eight `.pyd` modules and `py_reviewer/state.py` with
`state.<ver>.pyd` (project file, CSV / SQLite / YOLO exports), so neither the algorithm nor the
export layout is shipped as readable Python; `__init__.py` stays plain because it only holds the
version and the method table. The extensions are CPython 3.12 / x64 specific,
so rebuild them for every interpreter version shipped. Verification on three dish-days of
`G:\261106` (85 boxes): detection counts, box coordinates, scores and verdicts are bit-identical
to the source build; the 135-test suite passes inside the compiled release too. Typed loop hints
(`@cython.locals`) are in place for the correction and analysis loops and the build uses `-O3`,
but the measured gain is within noise: a dish-day spends its time in ONNX Runtime and JPEG decoding
(~75 %), not in Python-level loops, so treat the compiled build as a source-hiding measure, not a
speed-up.

## Repository layout

```
py_reviewer/        application package (PyQt6 GUI, state, exports, i18n)
py_ablation/        detection and viability analysis library
tools/              evaluate.py, make_demo.py, make_expected.py, build_release.py
tests/              pytest suite + expected output of the demo run
demo_data/          two dish-days for installation checks
reference_data/     reference annotations and the annotation protocol (see its README)
docs/               evaluation guide, SoftwareX code metadata, release checklist
Assets/Weights/     ONNX detector weights; the article's D6 example uses y11n-e10.onnx
```

## Documentation

- `py_reviewer/README.md` — workflow, parameters, output schema, keyboard/mouse reference;
- `docs/evaluation_guide.md` — reference-data formats, the four evaluation commands, and the
  protocol behind each table of the manuscript;
- `docs/softwarex_code_metadata.md` — code metadata used for the SoftwareX submission;
- `docs/release_checklist.md` — what is still required before publication.

## Quantitative evaluation

`tools/evaluate.py` measures the shipped code path, not a re-implementation:

| Command | Reports |
| --- | --- |
| `arms` | automatic vs interactive vs fully manual verdicts, scored against the manual gold standard (accuracy, kappa, unmatched animals) |
| `detect` | frame-level precision / recall / F1 against reference boxes |
| `viability` | confusion matrix, accuracy with 95 % CI, sensitivity, specificity, Cohen's kappa |
| `gain` | boxes removed / added and verdicts switched by the manual review step (two snapshots) |
| `edits` | audit trail from `review_edits.csv`: deletions, additions, splits, verdict flips, operator minutes per dish-day |
| `sampling` | verdict stability versus the number of sampled frames |

Example:

```bat
python tools\evaluate.py arms --review <run>\ReviewOutput\review_per_worm.csv --manual reference_data\experiment\manual.csv
python tools\evaluate.py detect --data demo_data --out eval_results
python tools\evaluate.py viability --pred review_per_worm.csv --gt reference_data\verdicts.csv
python tools\evaluate.py edits --data demo_data --out eval_results
```

See `docs/evaluation_guide.md` for the reference formats and the caveats. Reference
annotations live in `reference_data/`; the boxes shipped inside `demo_data` come from the
detector itself and are only a regression baseline, not accuracy ground truth.

## Performance

On a 4-core CPU: about 50 ms per detected frame (`best11.onnx`), 5–10 ms per animal for the
viability stage, 38–40 ms per frame for interactive playback (1280 px preview, 24-frame LRU
cache). One dish-day with 12 sampled frames takes about 2.4 s to detect and 0.2 s to classify
34 animals.

## License

GNU Affero General Public License v3.0 (`LICENSE`), covering the source code, the helper
scripts, the demo recordings and the distributed detector weights (`best.onnx`,
`best11.onnx`, `y11n-e10.onnx`). Reference annotations in `reference_data/` are released
under CC BY 4.0 unless stated otherwise.

**Provenance of the model weights.** The weights shipped in `Assets/Weights/` were trained
by this team on our own plate images; the detector architecture and training pipeline come
from Ultralytics YOLO (YOLOv5 / YOLOv8 / YOLO11), which is licensed AGPL-3.0, and models
produced by that training code carry the same licence. We therefore release the whole
project — application, training scripts and weights — under AGPL-3.0, so that anyone who
receives it can also obtain the corresponding source. If you need to embed this software in
a closed product, contact the authors about a separate licence.

## Citation

See `CITATION.cff`. Qizhao Lin and Wenyin Chen, School of Internet of Things and Artificial
Intelligence, Fujian Polytechnic of Information Technology, Fuzhou 350003, Fujian, China.
Correspondence: Wenyin Chen, 1092947606@qq.com.
