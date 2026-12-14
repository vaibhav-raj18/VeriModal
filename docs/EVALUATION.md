# Evaluating the model honestly

VeriModal has an academic target of **at least 90% accuracy**. That is a goal to work towards, not a
number the software is allowed to display. **No accuracy has been measured for this project yet**: the
checkpoint has been recovered and run, but no labelled dataset has been evaluated and no
`models/evaluation_report.json` exists. `evaluate_model.py` itself is covered only by unit tests on
synthetic data. This page describes the only supported way to produce a real result.

## Rules

1. **Held-out data only.** The evaluation set must not overlap the training data. All frames and crops
   from one source video belong to the same split. The script cannot check this; you must.
2. **Fixed threshold.** The decision threshold is 0.5 by default. Choose any other threshold on a
   separate *validation* split, then evaluate the untouched *test* split once. Never tune on the data you report.
3. **Report only what the data shows.** A result is a statement about *your* dataset, not about the real world.
   Published benchmark numbers (for example from the Katamneni and Rattani 2024 paper) are not this project's results.
4. **The report file is a gate.** `models/evaluation_report.json` is what lifts the application's
   "unvalidated" cap, so it is written only when you pass `--write-report`.

## Dataset layout

Both modes need two sub-folders named exactly `real` and `fake`:

```
D:\data\test_crops\
    real\   *.jpg *.png ...      (cropped face images of genuine people)
    fake\   *.jpg *.png ...      (cropped face images from manipulated videos)

D:\data\test_videos\
    real\   *.mp4 *.mov *.avi *.mkv *.webm
    fake\   *.mp4 ...
```

Keep datasets outside the repository (`VeriModal-Backend/eval_data/` is ignored by Git if you prefer to keep them nearby).
Respect each dataset's licence and consent terms. The repository's `VeriModal-Backend/processed/` folder
contains sample frames of real people and **is not a labelled evaluation set**.

## Running it

```bat
cd VeriModal-Backend
venv\Scripts\activate

REM image-level metrics on face crops (fast, tests the classifier alone)
python scripts\evaluate_model.py crops D:\data\test_crops --dataset "My test crops"

REM video-level metrics through the whole detection and aggregation pipeline (slow on CPU)
python scripts\evaluate_model.py videos D:\data\test_videos --dataset "My test videos"

REM add --write-report only for the final run on the TEST split
python scripts\evaluate_model.py crops D:\data\test_crops --dataset "My test crops" --write-report
```

Options: `--threshold 0.5` (probability above which a sample counts as fake). Preprocessing
assumptions are changed with environment variables, not flags, for example:

```bat
set VERIMODAL_FAKE_CLASS_INDEX=0
set VERIMODAL_INPUT_SIZE=299
python scripts\evaluate_model.py crops D:\data\validation_crops --dataset "validation split"
```

## What it reports

Accuracy, precision, recall (sensitivity), specificity, F1, ROC AUC, the confusion matrix, the number
of samples, the number skipped (unreadable files, no usable face), and the settings used. The report
also records **which checkpoint it describes** (file size and SHA-256) and the model settings it was
made with (input size, fake class index, normalisation, inference engine), so it cannot be reused
for a different file or configuration. It prints a
`label_mapping_warning` when AUC is below 0.4, which means the model separates the classes well but
**with the labels swapped**: set `VERIMODAL_FAKE_CLASS_INDEX` to the other value (0 or 1) and re-run on the validation split.

Imbalanced data makes accuracy misleading, so read precision, recall and AUC next to it.

## How the application uses the report

When `models/evaluation_report.json` exists, the **Model Evaluation** page lists its numbers with the
dataset name, sample count and threshold, and says the numbers apply to that dataset only. The cap on
verdicts (see [ARCHITECTURE.md](ARCHITECTURE.md#validation-gate)) is lifted only if the report has at
least 100 samples (`VERIMODAL_VALIDATION_MIN_SAMPLES`), accuracy of at least 0.80
(`VERIMODAL_VALIDATION_MIN_ACCURACY`), and no label-mapping warning, **and** the report's checkpoint
SHA-256 and model settings equal those of the checkpoint currently in use (otherwise the interface
says why the report does not apply). These gate values are safety checks for a university prototype,
not claims of fitness for real-world decisions.

The recovered checkpoint's SHA-256 is `032745b0e44a5dc9c6ab3b264de490a18ec79ac5de22811af93c98e3896d6ec9`.
Because the class order and input size are not stored in the file, the first evaluation also settles
them: evaluate on a validation split, change one setting at a time (see
[MODEL_SETUP.md](MODEL_SETUP.md#5-settle-the-open-assumptions-with-labelled-data)), and write the
report only for the final, untouched test split.

To remove a stale or wrong report, delete `models/evaluation_report.json`; the application returns
to "unvalidated".

## If the result is below 90%

That is a legitimate finding and should be reported as it is. Things worth trying, each judged on the
validation split and never on the test split: confirm class order and input size
([MODEL_SETUP.md](MODEL_SETUP.md)), check face-crop margin, compare detectors (MTCNN vs Haar), look
at where errors cluster (low light, compression, small faces), and consider fine-tuning on more diverse
training data. Lowering the bar, moving the threshold on test data, or hiding failures is not acceptable.

## Not covered by any evaluation yet

The audio quality analysis and the audio-visual consistency estimate have no labels and no accuracy:
they are informational and never change the verdict. There is no audio deepfake detector in this
repository, so no audio deepfake score exists.
