# Annotation protocol (reference data)

Describe how the references in this folder were produced. Reviewers of SoftwareX accept a
rule-based viability score only if the reference standard is explicit. Keep this file honest
about who annotated, on what screen, and how disagreements were resolved.

## 1. Animals (box-level reference)

1. Freeze the reference frame per dish-day: the frame with the most detections, i.e. the frame
   the tool displays (`BaseFrame` in `review_per_worm.csv`).
2. Annotate every animal visible in that frame as a tight bounding box (`x y w h`, top-left
   corner, pixels).
3. Include animals touching the dish rim; exclude bubbles, debris and out-of-focus objects.
4. A box holds exactly one animal. If two worms touch, draw two boxes rather than one.
5. Dense clusters: zoom to native resolution; if a boundary cannot be decided, exclude the
   whole cluster and record how many clusters were excluded.
6. Two annotators label a subset independently; a third person adjudicates differences.
   Report the subset size and the box-level IoU agreement (≥ 0.5 counted as the same animal).

## 2. Viability verdicts

An animal is **alive** when its body position or shape changes between at least one pair of
frames within the reviewed sequence; otherwise it is **dead**. Concretely:

- use the playback bar (`▶ Play sequence`, 8 fps) plus single-frame stepping, not a single still;
- a 1–2 px shift caused by stage drift is not movement — require a visible change of posture or
  position inside the box;
- animals whose box is clipped by the field of view are excluded from the reference table;
- if an animal is ambiguous after full playback, exclude it and report the exclusion count;
  do not force it into the binary table.

Record the per-animal verdict in `verdicts.csv` with the box centre of the reference frame.

## 3. Independence from the automatic result

The reference must be produced without seeing the automatic verdict, otherwise kappa only
measures self-consistency. Practical order:

1. run the tool and export `review_per_worm.csv` (this is the prediction);
2. hide the Alive column (or annotate from the raw frames in a separate viewer);
3. produce `verdicts.csv` from scratch;
4. compare with `tools/evaluate.py viability`.

If the reference was produced *after* seeing the automatic verdict, say so in the manuscript —
the numbers then describe reviewer agreement, not accuracy.

**What was actually done here.** The 27 reference frames came from batch `260116` (dishes B1, C2,
D3; nine dish-days each). The verdicts were written by one annotator (the first author) who
played the full day's recording and judged movement, editing the `1/0` column of the automatic
method-C labels. The box coordinates were therefore inherited from the detector, so no
inter-annotator kappa was measured and the reported accuracy is **agreement with a video-based
human verdict, not detector accuracy**. The manuscript states this, and no claim about detector
quality is made.

## 4. What to report alongside the tables

- number of dish-days, frames and animals in the reference set;
- who annotated (initials/roles, experience with the assay);
- excluded animals and excluded clusters, with reasons;
- inter-annotator kappa on the double-annotated subset;
- onnxruntime version and the machine used (see `requirements-lock.txt`).

## 5. Files to keep

- `reference_data/boxes/*.txt` — frame-level boxes;
- `reference_data/verdicts.csv` — verdict table;
- the raw `review_per_worm.csv` of the run being compared (not in this folder; archive it with
  the results);
- the two project snapshots for the review-gain table (`auto.json`, `reviewed.json`).
