# Testing record

Every row says what was actually run, where, and the result.

* **PASSED**: executed and succeeded.
* **FAILED**: executed and did not succeed.
* **BLOCKED**: could not be run in the build environment (reason given).
* **NOT TESTED**: nobody has run it.

Nothing here is a claim about detection accuracy: **no accuracy has been measured** because no
labelled dataset has been evaluated.

## Build environment (where everything below was run)

Linux container, Python 3.13, **2 vCPU Intel Xeon @ 2.30 GHz, 8 GB RAM**, CPU only, FFmpeg present,
OpenCV 5.0, NumPy 2.5, Flask 3.1, **onnxruntime 1.29.0**, Node 22. **Not installed and not
installable** (network and package installs are blocked there): `torch`, `torchvision`, `timm`,
`librosa`, `facenet-pytorch`, `flask-cors`, `soundfile`, and every npm package. This is **not** the
target laptop (see "Not tested on the Windows laptop").

## Automated backend tests

Command: `python -m pytest tests -q` in `VeriModal-Backend`. **135 tests are collected**:
`test_api.py` 23, `test_units.py` 34, `test_checkpoint.py` 37, `test_checkpoint_tools.py` 33,
`test_onnx_engine.py` 8.

| Configuration | Result |
| --- | --- |
| Default (no face frames) | **PASSED: 130 passed, 5 skipped** (the 5 are face-pipeline tests that need `VERIMODAL_TEST_FACE_FRAMES`) |
| `VERIMODAL_TEST_FACE_FRAMES` set to a folder of frames containing faces | **PASSED: 135 passed, 0 skipped** |
| Same, with `models/xception_model.pt` temporarily hidden | **PASSED: 133 passed, 2 skipped** (the two tests that need the real checkpoint skip themselves; the file was restored and its SHA-256 re-checked) |

**Why this differs from earlier records (52 passed + 4 skipped, or 56 passed).** Those were counted
when only `test_api.py` and `test_units.py` existed (22 + 34 = 56 tests). Since then 79 tests were
added: checkpoint loading and validation (37), checkpoint recovery and inspection tools (33), ONNX
engine (8, including one that runs the full-size graph on the real weights), and one real-inference
API test. 56 + 79 = 135. The numbers above were
re-run on the current branch, not carried over.

What the tests cover:

* **Signals and fusion**: audio level/clipping/silence on synthetic signals; audio-visual consistency
  (detects synchrony, recovers lag, not significant for independent signals); face tracking; visual
  aggregation; every fusion verdict, the validation cap, inconclusive without visual evidence, never an
  invented audio score, audio-visual never changing the verdict.
* **Checkpoint states**: missing, unreadable, invalid, incompatible (wrong class count, different
  architecture), non-finite weights, missing runtime, transient failures not cached, replacing the file
  clears a cached failure, evaluation reports bound to the checkpoint SHA-256 and settings.
* **Recovery tooling**: a synthetic RAR5 multi-volume writer is used to test `reconstruct_checkpoint.py`
  (round trip, one flipped bit, damaged header, truncated or swapped volume, missing, duplicate and
  extra volumes, compressed and encrypted archives refused, existing different output never
  overwritten). The allow-listed checkpoint reader refuses a hostile pickle.
* **API**: health, CORS origin, JSON 404, bad uploads (missing, wrong extension, corrupt, text renamed
  `.mp4`, empty), sanitised names, malformed ids, no faces gives INCONCLUSIVE, video without audio,
  re-analysis, result before completion gives 409, delete removes everything, undecodable video fails
  cleanly, **missing checkpoint still returns detection evidence and no score** (hermetic: it points the
  loader at a missing file), classifier crash survived, cancellation, evidence retrieval and
  path-traversal refusal.
* **Real inference through the API with no stub** (`test_real_checkpoint_inference_is_genuine_and_repeatable`):
  `mode` is `checkpoint`, an engine is named, scores are in range, faces get different scores, two runs
  give identical results, and an unvalidated model cannot produce a confident verdict.
* **Not covered by an automated test:** the 413 oversize-upload response and configuration clamping.

**Limits of these tests.** Tests that install a *stub* classifier (scripted scores, labelled
`mode: test-stub`) prove the plumbing and the honesty rules, nothing about the model. The loader tests
for the PyTorch path use *fake* `torch`/`timm` modules, so they prove the decision logic, not real
PyTorch compatibility. The ONNX graph tests use random numbers as weights to check the arithmetic.
None of this is an accuracy test.

## Checkpoint recovery

| Check | Result |
| --- | --- |
| 24 volumes present, all RAR5 stored, no encryption, volume numbers 0 to 23, all header CRCs | **PASSED** (`reconstruct_checkpoint.py --list`) |
| Extraction: 250,177,879 bytes; CRC32 `d2e79e2a` equals the archive's; SHA-256 `032745b0e44a5dc9c6ab3b264de490a18ec79ac5de22811af93c98e3896d6ec9`; 750 zip entries pass CRC32 | **PASSED** (done twice; the second extraction is byte-identical to the file in use) |
| Existing checkpoint protected from overwrite | **PASSED** (re-running against the existing identical file reports "already present"; a different file is never replaced without `--replace`) |
| Size equals the original in Google Drive | **PASSED** (250,177,879 bytes) |
| Byte-for-byte equality with the Drive original | **NOT TESTED.** The Drive connector reports the original's size (250,177,879) and one revision but **no checksum**, and returns file content inline as base64, which is not workable for 250 MB. To close this: on the machine that holds the original run `certutil -hashfile xception_model.pt SHA256` and compare with `032745b0e44a5dc9c6ab3b264de490a18ec79ac5de22811af93c98e3896d6ec9`. Do not treat the matching size as verification. |
| File is not tracked by Git | **PASSED** (0 tracked `.pt`/`.onnx`/`.pth`; `**/*.pt` is ignored) |
| Torch-free inspection (`inspect_checkpoint.py`) | **PASSED**: 276 tensors match the reference spec in name, shape and order; all weights finite; head 2 classes; AdamW optimiser state present and ignored; no class names, input size or normalisation stored |

## Model, engine and inference

| Item | Result |
| --- | --- |
| Application loader loads the real checkpoint (ONNX engine) | **PASSED**: state `ready`, 0.6 s, resident memory about 517 MB after load |
| End-to-end analysis of a 10 s, 640x360 test video through the API with the real checkpoint | **PASSED**: 15 frames, 17 faces detected (Haar), 14 used for the verdict, `mode: checkpoint`, engine `onnxruntime`, video score 2.78 %, 0 of 15 frames flagged, verdict `INCONCLUSIVE` (the rules alone said "Likely genuine"; capped because the model is unvalidated), 3.5 s total (1.9 s visual), peak memory 684 MB, batch size 8, 2 threads. Every analysed frame has a timestamp (0.0 s to 9.9 s). The annotated evidence image is served. Deleting the analysis returns 404 afterwards. **The test video is unlabelled (frames of real people plus a tone): this score is not evidence of anything.** |
| Inference time per face, 2 vCPU Xeon | About 0.033 to 0.036 s for batches of 1 to 8; results identical across repeats and across batch sizes (max difference 0.0) |
| ONNX graph vs timm `legacy_xception` source | **PASSED (code review)**: stem strides and padding, 12 block definitions, rep order, skip rules, max-pool, both exit activations, global average pool, no bias on convolutions, batch-norm eps 1e-5 all match |
| Full-size ONNX graph with the real weights vs an independent float64 NumPy forward pass | **PASSED**: max relative logit difference 2.6e-6 (real crops) and 2.8e-7 (noise), identical predictions (regression test `test_full_size_graph_with_the_real_checkpoint_matches_numpy`) |
| **ONNX vs real PyTorch/timm on this checkpoint (logits and probabilities)** | **NOT VERIFIED. BLOCKED here** (PyTorch cannot be installed). Run `python scripts\validate_checkpoint.py` with PyTorch, timm and onnxruntime installed; its "ONNX engine parity" line is the comparison. |
| **Real PyTorch inference** | **NOT TESTED. BLOCKED here.** |
| Checkpoint loads into real `timm.create_model("legacy_xception")` | **NOT TESTED. BLOCKED here** (checked against VeriModal's reference spec instead) |
| Class order, input size, face-crop margin | **UNVERIFIED** (no labelled data). Indicative evidence only: see [MODEL_SETUP.md](MODEL_SETUP.md#4-what-the-file-itself-suggests-indicative-not-proof) |
| Sensitivity to the resize method (17 crops of 46 to 120 px) | Measured: bilinear to bicubic changes the fake probability by up to 0.40, to area by up to 0.83 (1 and 3 of 17 faces cross 0.5). A reason to keep PIL bilinear and to evaluate before trusting scores. |
| Evaluation on labelled data (`evaluate_model.py`) | **NOT TESTED** (no labelled dataset). The metric functions are unit-tested on synthetic labels. No accuracy, precision, recall, F1, AUC or confusion matrix exists. |
| `scripts\validate_checkpoint.py` without PyTorch | **PASSED**: runs the torch-free checks, reports which authoritative checks did not run |
| Its PyTorch path and the ONNX-parity step | The parity step was exercised with a stand-in reference only (to check the script's mechanics). **NOT TESTED** with real PyTorch. |
| MTCNN detector path; `librosa` feature path | **NOT TESTED** (packages not installable here; Haar and NumPy/SciPy paths tested) |
| Audio deepfake detector | **Does not exist** (audio is analysed for quality only) |
| Poor-quality-video and multi-face scenarios with the real model | **NOT TESTED** |

## Integration and interface checks

The interface was exercised in Chromium (Playwright) with **React 19.2.8**, **stubbed**
`lucide-react` and `react-router-dom`, the project's real CSS, and the **real Flask backend running
the real checkpoint**. This is a harness, **not** the pinned React 18 dependencies and **not** a Vite build.

| Check | Result |
| --- | --- |
| `npm install` of the pinned dependencies | **BLOCKED** (network closed; the npm cache is empty; npm fails with "Exit handler never called" / ENOTCACHED; `npm ci --offline` fails the same way). Attempted several times across the work, including after the npm cache was looked for again: there is no cache directory, and no Vite or React 18 anywhere on the machine (only React 19 and esbuild in a tools folder). |
| `npm run build` (Vite production build, React 18) | **NOT RUN** (depends on the install). An esbuild bundle of `src/main.jsx` succeeded; **that is a syntax and import check, not a Vite build.** |
| `npm test` (`node --test`, model-status wording) | **PASSED**: 11 tests (stub is never "genuine", unavailable states each get a title and action, "validated" only when the backend says so, no-score wording). Mutation-checked: two deliberate breakages made it fail. |
| `npm run audit` (static guard: no random numbers, seeded traces or sample data reach real results; samples must be labelled) | **PASSED**: 43 source files |
| React 18 compatibility scan (no `use`, `useActionState`, `useFormStatus`, `useOptimistic`; `createRoot`, `forwardRef`, `Context.Provider`) | **PASSED** (static scan, not a build) |
| Icon names not present in the original commit (`CircleHelp`, `ImageOff`, `RotateCcw`, `Target`, `Trash2`) | Exist in a recent Lucide icon set (via `react-icons` 5.7). **Not verified against `lucide-react` ^1.82** (needs the install). |
| Upload with progress, polling, report with banner, "Inconclusive" verdict, 2.8 % uncalibrated score and the cap explanation, **real model** | **PASSED** |
| "Scored by the Xception checkpoint: 14 faces scored with the onnxruntime engine", model-status banner "Visual model loaded, not validated" | **PASSED** |
| Frames tab (15 cards, 15 of 15 images loaded), frame modal, Audio & sync tab ("not evidence that audio is real or synthetic", "Audio Deepfake Detector: Not available"), Technical tab, "Delete uploaded data" returns to the empty state | **PASSED** (Export JSON not exercised) |
| Illustrative sample reports carry "Illustrative sample report, not a model result" | **PASSED** |
| Overview and Model Evaluation pages show "Not measured" / "No held-out evaluation has been recorded" | **PASSED** |
| Corrupt file: error with "Try again"; Cancel shows "Analysis cancelled"; re-run after cancel completes | **PASSED** |
| Backend offline: "Backend not reachable", upload disabled, pages degrade without errors | **PASSED** |
| Mobile width (390 px): no horizontal overflow | **PASSED** |
| Console and page errors during all of the above | None |
| Missing-checkpoint banner in the browser | **NOT TESTED in a browser** (state-to-wording mapping is unit-tested; the API behaviour is tested) |

## Not tested on the Windows laptop

Nothing in this project has been executed on Windows 11 or on the Core Ultra 5 226V / 16 GB / Arc 130V
laptop. Specifically **NOT TESTED**: `setup_windows.bat`, `run_backend.bat`, `run_tests.bat`, the
Windows branches of `utils/resources.py`, `python scripts\reconstruct_checkpoint.py` on Windows
paths, `npm install` / `npm run dev` / `npm run build`, PyTorch and timm installation, MTCNN
installation, the ONNX engine on that CPU, timing and memory on that machine, and any use of the Intel
Arc GPU (it is not used; inference is CPU-only by design). The `.bat` files use CRLF line endings.

## How to repeat

```bat
cd VeriModal-Backend
run_tests.bat
python scripts\check_environment.py
python scripts\inspect_checkpoint.py
python scripts\validate_checkpoint.py
cd ..\verimodal-deepfake-intelligence
npm test
npm run audit
npm run build
```

Record your own results next to these tables (date, machine, command, outcome). Do not mark a row
PASSED without having run it.
