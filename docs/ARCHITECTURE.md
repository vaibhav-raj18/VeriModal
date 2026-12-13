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
| Visual model | `services/deepfake_classifier.py` | Lazy-loaded Xception, CPU batches of 8, model cached after first load |
| Aggregation | `services/visual_aggregation.py` | Per-face to per-track to per-frame to video score |
| Audio | `services/audio_processing.py`, `audio_quality_analysis.py`, `audio_feature_extraction.py`, `audio_detector.py` | FFmpeg extraction to 16 kHz mono WAV, quality measurements, features. `audio_detector.py` defines the detector interface; the default implementation reports "unavailable" |
| A/V consistency | `services/av_consistency.py` | Mouth-region motion vs speech energy, with a permutation test |
| Fusion | `services/fusion.py`, `model_validation.py`, `metrics.py` | Rule-based verdict, validation gate, evaluation metrics |
| Evidence | `services/evidence.py` | Annotated frames and face crops saved as JPEGs |
| Interface | `verimodal-deepfake-intelligence/src` | Upload, progress, report, evaluation page, methodology |

Heavy libraries (`torch`, `timm`, `facenet_pytorch`, `librosa`) are imported only when needed, so the
server starts and reports a clear status even when they are missing.

## Visual path

1. **Sampling.** About 1.5 frames per second, never fewer than 10 or more than 24 frames in total, so
   the cost of a job is bounded regardless of video length.
2. **Detection.** MTCNN when installed (better with angled faces), otherwise the OpenCV Haar cascade
   (frontal faces only). Detections below 0.90 confidence or smaller than 40 px are dropped.
3. **Quality.** Each crop gets size, blur (Laplacian variance) and edge-clipping measurements. Crops
   below 64 px, or too blurry, are *recorded but not classified*, and are listed as skipped with the reason.
4. **Classification.** The crop is resized to `VERIMODAL_INPUT_SIZE` (default 224), normalized, and
   scored by Xception; the output at `VERIMODAL_FAKE_CLASS_INDEX` is the fake probability. Both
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
no label-mapping warning, the verdict is capped: LIKELY_MANIPULATED becomes **SUSPICIOUS** and
LIKELY_GENUINE becomes **INCONCLUSIVE**, with `capped_by_validation: true` and the uncapped value kept in
`verdict_before_validation_cap` for transparency. Until a report is written (see
[EVALUATION.md](EVALUATION.md)) the system therefore cannot make a confident claim either way.

## Security and robustness

- Uploads: extension allow-list (mp4, mov, avi, mkv, webm), size limit (500 MB default), content
  probed with ffprobe and OpenCV (a text file renamed to `.mp4` is rejected), random hex ids, no
  user-supplied path is ever joined into a file path, evidence endpoints accept only strictly patterned file names.
- CORS is limited to the local development origins (`VERIMODAL_CORS_ORIGINS` to change).
- The server binds to `127.0.0.1` by default. There is **no authentication**: do not expose it to a
  network without adding it.
- Model weights load with `weights_only=True`.
- No secrets live in the repository; `.env` files are ignored by Git.
- Uploaded videos and generated evidence stay on disk until the user clicks "Delete uploaded data"
  (`DELETE /api/analysis/<id>`). Nothing is sent to any third party.

## Performance design (CPU, 8 to 16 GB RAM)

Bounded frame count, one job at a time, batch size 8, cached model, limited PyTorch threads
(`min(4, cores)`), audio-visual analysis capped to the first 30 s, and only the sampled frames are
read (by seeking), so the whole video is never held in memory. Real timings on the target machine have **not** been
measured (see [TESTING.md](TESTING.md)).

## Frontend

React 18 with React Router. `src/services/api.js` is the only module that talks to the backend;
`src/hooks/useAnalysisJob.js` drives upload and polling; `src/context/BackendContext.jsx` supplies
backend health and evaluation status to every page; `src/components/analysis/BackendReport.jsx`
renders result schema 2.0. The pre-existing visual design was kept. The illustrative sample reports that
remain are labelled "Illustrative sample report, not a model result" everywhere they appear, and no
prediction is derived from a file name or hash any more.
