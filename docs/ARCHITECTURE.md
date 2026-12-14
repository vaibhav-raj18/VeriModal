# Architecture

```
Browser (React + Vite, port 5173)                Flask API (port 5000, CPU only)
  upload (XHR, progress)  --POST /api/analyze-->   save file (validated, size-limited, random id)
  poll status             <-GET .../status-----    background worker (1 job at a time)
  report + evidence       <-GET .../result-----      1. probe streams (ffprobe)
  annotated frames/crops  <-GET /api/evidence/*      2. sample frames (1.5 per second, 10..24 frames)
                                                     3. detect faces (MTCNN, else Haar)
                                                     4. quality checks + face tracks
                                                     5. Xception scores each usable face crop
                                                     6. aggregate per track and per frame
                                                     7. audio extraction + quality analysis
                                                     8. audio-visual consistency (informational)
                                                     9. fusion + validation gate -> result JSON
```

## Components

| Part | Files | Role |
| --- | --- | --- |
| Settings | `config.py` | Every threshold and path, overridable with `VERIMODAL_*` variables |
| HTTP layer | `app.py`, `routes/video_routes.py`, `utils/` | Endpoints, upload validation, error JSON, CORS |
| Job runner | `services/jobs.py`, `services/analysis_pipeline.py` | One analysis at a time on a worker thread, with stage-by-stage progress and cancellation |
| Video | `services/video_processing.py` | `ffprobe`/OpenCV probing, frame sampling |
| Faces | `services/face_detection.py`, `face_tracking.py` | MTCNN or Haar detection, quality metrics (size, blur, edge clipping), simple tracks across frames |
| Visual model | `services/deepfake_classifier.py`, `checkpoint_compat.py`, `checkpoint_reader.py`, `xception_reference.py`, `onnx_engine.py` | Xception on CPU through one of two engines (PyTorch+timm, or ONNX Runtime built from the checkpoint weights). Loader with explicit states, compatibility check against the reference architecture, background preload at start-up, optional idle unload, memory-aware batch size, model cached after first load |
| Aggregation | `services/visual_aggregation.py` | Per-face to per-track to per-frame to video score |
| Audio | `services/audio_processing.py`, `audio_quality_analysis.py`, `audio_feature_extraction.py`, `audio_detector.py` | FFmpeg extraction to 16 kHz mono WAV, quality measurements, features. `audio_detector.py` defines the detector interface; the default implementation reports "unavailable" |
| A/V consistency | `services/av_consistency.py` | Mouth-region motion vs speech energy, with a permutation test |
| Fusion | `services/fusion.py`, `model_validation.py`, `metrics.py` | Rule-based verdict, validation gate, evaluation metrics |
| Evidence | `services/evidence.py` | Annotated frames and face crops saved as JPEGs |
| Interface | `verimodal-deepfake-intelligence/src` | Upload, progress, report, evaluation page, methodology |

Heavy libraries (`torch`, `timm`, `onnxruntime`, `facenet_pytorch`, `librosa`) are imported only when
needed, so the server starts and reports a clear status even when they are missing.

### Inference engines

`VERIMODAL_INFERENCE_ENGINE` is `auto` (default: PyTorch+timm when both are installed, otherwise ONNX
Runtime), `torch` or `onnx`. The engine in use is part of every result (`model.settings.engine`) and
of every evaluation report.

* **torch**: builds `timm.create_model("legacy_xception", num_classes=2)` and loads the checkpoint with
  `weights_only=True`. In the cloud build this path was exercised only with *fake* `torch`/`timm`
  modules, because PyTorch could not be installed there. It has not been run on the real checkpoint.
* **onnx**: reads the checkpoint with an allow-listed unpickler (no code in the file can run),
  checks every tensor name and shape against `xception_reference.py` (which was compared with timm's
  `legacy_xception` source), and writes an ONNX graph (opset 13) from those weights with a small
  built-in protobuf writer, so the `onnx` package is not needed. Run on the real checkpoint it
  reproduces an independent float64 NumPy implementation of the same architecture to about 1e-6
  relative logit error. It has not been compared with PyTorch/timm.

### Loader states

`ready`, `not_loaded`, `loading`, `missing_dependencies`, `checkpoint_missing`,
`checkpoint_unreadable`, `checkpoint_invalid`, `checkpoint_incompatible`, `load_failed`, and
`test_stub` (tests only). A failed load is remembered against the file's size and modification time,
so it is not retried on every request, but replacing the file clears it; transient failures are not
cached. In any state other than `ready` no score is produced and the verdict is INCONCLUSIVE.

## Visual path

1. **Sampling.** About 1.5 frames per second, never fewer than 10 or more than 24 frames in total, so
   the cost of a job is bounded regardless of video length.
2. **Detection.** MTCNN when installed (better with angled faces), otherwise the OpenCV Haar cascade
   (frontal faces only). Detections below 0.90 confidence or smaller than 40 px are dropped.
3. **Quality.** Each crop gets size, blur (Laplacian variance) and edge-clipping measurements. Crops
   below 64 px, or too blurry, are *recorded but not classified*, and are listed as skipped with the reason.
4. **Classification.** The crop is resized to `VERIMODAL_INPUT_SIZE` (default 224, PIL bilinear),
   normalized with ImageNet mean/std, and scored by Xception; the output at `VERIMODAL_FAKE_CLASS_INDEX` is the fake probability. Both
   settings are unverified assumptions (see [MODEL_SETUP.md](MODEL_SETUP.md)).
5. **Aggregation.** Face scores are combined per track (faces that continue across frames), so one
   noisy crop cannot decide the video; the video score comes from the most suspicious *well-observed*
   track. A frame is *flagged* when its average face score reaches the provisional threshold of 50%.
6. **Localization.** The result lists, for each sampled frame, its status, flagged or not, the
   average score, and the individual faces with their crops. It is **frame and face level**. There are
   no pixel-level heatmaps or manipulated-region masks, and none are claimed.

No face, or no usable face, is reported as **no visual evidence**, never as "genuine".

## Audio path

- The audio is extracted with FFmpeg (timeout 300 s) and measured: level, clipping, noise floor,
  silence ratio, speech fraction, bandwidth, with a quality rating and warnings.
- **There is no audio deepfake detector.** The result always states `deepfake_detector.available: false`
  with a reason. A real detector can be added by subclassing the interface in `services/audio_detector.py`
  and calling `register_audio_detector`; until then the audio section describes quality only.
- **Audio-visual consistency** correlates mouth-region motion with the speech energy envelope over lags
  of up to 500 ms and tests it against shuffled alignments (300 circular shifts). It needs at least 3 s of
  speech and 60% face coverage; otherwise it reports "insufficient data". It is a *preliminary
  indicator*, is shown separately, and **never changes the verdict**.

## Fusion

The verdict depends on the visual evidence alone. Rules, in order (thresholds are provisional and
configurable; see `config.py`):

1. No usable visual evidence (model unavailable, no faces, no usable faces, error) gives **INCONCLUSIVE**.
2. Fewer than 5 scored faces or fewer than 3 scored frames gives **INCONCLUSIVE**.
3. Video score of at least 70% and at least half the frames flagged gives **LIKELY_MANIPULATED**.
4. Video score of at most 30% and at most 10% of frames flagged gives **LIKELY_GENUINE**.
5. Video score of at least 50%, or at least 30% of frames flagged, gives **SUSPICIOUS**.
6. Otherwise **INCONCLUSIVE**.

The result also carries `evidence_strength` (`insufficient`, `low`, `moderate`, `high`). `high` is
reachable only with a validated model whose *measured* accuracy is at least 0.90 and at least 20 faces.
The headline number is the visual model's score, labelled **uncalibrated** ("not the probability that
the video is fake"). There is no combined "overall confidence" figure, because none could be justified.
Every verdict ships with a plain-language list of reasons and caveats.

### Validation gate

Unless `models/evaluation_report.json` exists with at least 100 samples, accuracy of at least 0.80 and
no label-mapping warning, **and** was produced for the checkpoint now in use (same SHA-256) with the
same settings (input size, fake class index, mean, std, engine), and was not produced by a test stub,
the verdict is capped: LIKELY_MANIPULATED becomes **SUSPICIOUS** and
LIKELY_GENUINE becomes **INCONCLUSIVE**, with `capped_by_validation: true` and the uncapped value kept in
`verdict_before_validation_cap` for transparency. Until a report is written (see
[EVALUATION.md](EVALUATION.md)) the system therefore cannot make a confident claim either way. **No
evaluation report exists for the recovered checkpoint**, so it runs capped.

## Security and robustness

- Uploads: extension allow-list (mp4, mov, avi, mkv, webm), size limit (500 MB default), content
  probed with ffprobe and OpenCV (a text file renamed to `.mp4` is rejected), random hex ids, no
  user-supplied path is ever joined into a file path, evidence endpoints accept only strictly patterned file names.
- CORS is limited to the local development origins (`VERIMODAL_CORS_ORIGINS` to change).
- The server binds to `127.0.0.1` by default. There is **no authentication**: do not expose it to a
  network without adding it.
- Model weights load with `weights_only=True` (PyTorch) or through the allow-listed reader (ONNX),
  which refuses any pickle global outside a short list of tensor-rebuilding functions.
- The checkpoint is never replaced silently: `scripts/reconstruct_checkpoint.py` refuses to overwrite a
  different existing file unless `--replace` is given, and then keeps the old one.
- No secrets live in the repository; `.env` files are ignored by Git.
- Uploaded videos and generated evidence stay on disk until the user clicks "Delete uploaded data"
  (`DELETE /api/analysis/<id>`). Nothing is sent to any third party.

## Performance design (CPU, 8 to 16 GB RAM)

Bounded frame count, one job at a time, cached model, limited threads (`min(4, cores)`),
audio-visual analysis capped to the first 30 s, and only the sampled frames are read (by seeking), so
the whole video is never held in memory. The classifier batch size is chosen from free memory
(`VERIMODAL_BATCH_SIZE=0`, the default: 1, 2, 4 or 8; a positive value fixes it). The model is loaded
in the background at start-up (`VERIMODAL_PRELOAD_MODEL`) and can be released when idle
(`VERIMODAL_MODEL_IDLE_UNLOAD_SECONDS`).

The demo machine is Windows 11 with an Intel Core Ultra 5 226V, 16 GB RAM, an Intel Arc 130V GPU and
477 GB storage. **Inference is CPU only; the Arc GPU is not used and GPU acceleration has not been
tested.** The defaults are conservative enough to fit an 8 GB machine, but that was not tested either.
Measured on a 2-vCPU, 8 GB Linux build container (not the laptop): model load 0.6 s, about 0.5 GB
resident with the model loaded, about 0.035 s per face, peak about 0.7 GB, and a 10 s test video
analysed end to end in about 3.7 s. Timings on the target machine have **not** been measured (see
[TESTING.md](TESTING.md)).

## Frontend

React 18 with React Router. `src/services/api.js` is the only module that talks to the backend;
`src/hooks/useAnalysisJob.js` drives upload and polling; `src/context/BackendContext.jsx` supplies
backend health and evaluation status to every page; `src/components/analysis/BackendReport.jsx`
renders result schema 2.0. The pre-existing visual design was kept. The illustrative sample reports that
remain are labelled "Illustrative sample report, not a model result" everywhere they appear, and no
prediction is derived from a file name or hash any more.
