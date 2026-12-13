# Testing record

Every row below says what was actually run, where, and the result. **Passed** means it was executed
and succeeded. **Blocked** means it could not be run in the build environment (reason given).
**Not tested** means nobody has run it. Nothing here is a claim about detection accuracy: **no
accuracy has been measured**.

Build environment: Linux container, Python 3.13, CPU only, `ffmpeg`/`ffprobe` present, OpenCV 5.0,
NumPy 2.5, Flask 3.1. **Not installed there and not installable** (package installs were blocked):
`torch`, `timm`, `librosa`, `facenet-pytorch`, `flask-cors`, `soundfile`, and the Node packages.

## Automated backend tests

Command: `python -m pytest tests -q` in `VeriModal-Backend`.

| Run | Result |
| --- | --- |
| With `VERIMODAL_TEST_FACE_FRAMES` pointing at sample frames that contain faces | **56 passed** |
| Without it | **52 passed, 4 skipped** (the skipped tests are the face-pipeline ones that need face images) |

What these cover: audio level, clipping and silence measurements on synthetic signals; audio-visual
consistency on synthetic signals (detects synchrony, recovers lag direction, is not significant for
independent signals, returns nothing for constant motion); face tracking; visual aggregation (video
score comes from the worst well-observed track, low-quality faces do not count, no scores means
"not analysed"); fusion (every verdict when validated, the validation cap, inconclusive without or
with too little visual evidence, never an invented audio score, audio-visual never changes the
verdict); checkpoint metadata handling (defaults marked unverified, `class_to_idx` overrides label
order, garbage metadata ignored, several state-dict layouts) and preprocessing shape/normalisation;
evaluation metrics (known values, inverted scores give AUC below 0.5); and the API (health, allowed
CORS origin, JSON 404, rejection of a missing file, bad extension, corrupt video, text file renamed
to `.mp4`, empty file, unsafe file names sanitised, malformed and unknown ids, no faces gives
INCONCLUSIVE not genuine, a video without audio, re-analysis by id, stage list, result before
completion gives 409, delete removes everything, a video the decoder cannot read fails cleanly,
the stub pipeline localizes and serves evidence, a classifier crash is survived, a missing model still
returns detection evidence, and cancellation). **Not covered by an automated test:** the 413 oversize
upload response and configuration clamping.

**Limit of these tests.** The face-pipeline tests use a **test stub classifier** that returns
scripted scores, and results from it are labelled `mode: test-stub`. They prove the plumbing
(detection to tracks to frames to fusion to evidence) and the honesty rules. They prove nothing about
the real Xception model.

## Integration checks (real Flask server, real browser)

| Check | Result |
| --- | --- |
| Chromium (Playwright) loads a page from `127.0.0.1:5173` and calls the real backend on `:5000` (CORS exercised): health, evaluation, XHR upload with progress to 100%, polling (`running` 0 to 14 to 64 to 72, then `completed` 100), result schema 2.0 | **Passed** |
| Result content for a 10 s test video (sample frames plus a sine tone): verdict INCONCLUSIVE, no headline score, visual `model_unavailable` (torch missing), 17 Haar faces, audio `completed`, audio detector unavailable, A/V consistency completed, 15 frames | **Passed** (this is the correct honest outcome without a model) |
| Annotated frame (640x360) and face-crop (109x109) images load from the evidence endpoints | **Passed** |
| Error handling: unknown id, bad id, `.txt` upload, deleted analysis | **Passed** (404 `not_found`, 404/400, 400 `unsupported_format`, 404 after delete) |
| Corrupt `.mp4` is rejected with "not a readable video" | **Passed** |

## Interface checks

The interface was rendered in Chromium with **React 19.2.8** and **stubbed** `lucide-react` and
`react-router-dom` (the pinned React 18 packages could not be installed), the project's real CSS, and
the real backend. Icons therefore appear blank in the screenshots.

| Check | Result |
| --- | --- |
| esbuild bundle of the whole app from `src/main.jsx` (syntax and local-import resolution; packages external), re-run after every edit | **Passed** |
| Idle page, upload, progress, full report (banner, caveats, modality cards, stats) | **Passed** |
| Frames tab (15 cards, 15 of 15 images loaded), frame modal with annotated image and face crop | **Passed** |
| Audio and sync tab, Technical tab, "Delete uploaded data" returns to the empty state (Export JSON was not exercised) | **Passed** |
| Illustrative sample report carries the "not a model result" warning | **Passed** |
| Overview and Model Evaluation pages show "Not measured" / "No held-out evaluation has been recorded" | **Passed** |
| Backend offline: banner "Backend not reachable", upload disabled, pages degrade without errors | **Passed** |
| Failed upload shows an error with "Try again"; retry works; Cancel shows "Analysis cancelled"; re-run after cancel completes | **Passed** |
| Mobile width (390 px): no horizontal overflow | **Passed** |
| Console/page errors during all of the above | None (only the expected 4xx network responses) |
| `npm install`, `npm run dev`, `npm run build` with the pinned React 18, real `lucide-react` and `react-router-dom` | **Blocked** (npm not available). Icon names used by the new components were not checked against `lucide-react` ^1.82 |

## Model and signal paths

| Item | Result |
| --- | --- |
| Checkpoint copied to `models/xception_model.pt` | **Blocked** (Drive connector cannot write a file to disk; see [MODEL_SETUP.md](MODEL_SETUP.md)) |
| `validate_checkpoint.py` without a checkpoint prints `[FAIL] file exists` and `Result: FAILED` instead of crashing | **Passed** |
| `check_environment.py` runs, reports missing optional packages as `[WARN]`, exits 0 | **Passed** |
| Checkpoint load, key match with `legacy_xception`, real forward pass | **Blocked / Not tested** |
| Real classification of real faces, class order, preprocessing correctness | **Blocked / Not tested** |
| Evaluation on labelled data (`evaluate_model.py`) | **Not tested** (no model, no dataset). The metric functions are unit-tested on synthetic labels |
| MTCNN detector path | **Not tested** (package not installable here; Haar path tested) |
| `librosa` feature path | **Not tested** (numpy/scipy path tested) |
| Audio deepfake detector | **Does not exist** |
| CPU time and memory on the i5-3330 / 8 GB target | **Not measured.** Bounded by design (see ARCHITECTURE) |
| Poor-quality-video and multi-face scenarios with the real model | **Not tested** |
| Windows execution of `setup_windows.bat`, `run_backend.bat`, `run_tests.bat` | **Not tested** (no Windows machine). The `.bat` files use CRLF line endings |

## How to repeat

```bat
cd VeriModal-Backend
run_tests.bat
python scripts\check_environment.py
python scripts\validate_checkpoint.py
```

Record your own results next to this table (date, machine, command, outcome). Do not mark a row
Passed without having run it.
