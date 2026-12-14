# API reference

Base URL: `http://127.0.0.1:5000/api`. All responses are JSON unless noted.

Successful responses are `{"status": "success", "data": …}` (or `"message"` for actions; the upload
returns `"status": "accepted"`). Errors are `{"status": "error", "message": "<human text>", "code": "<machine code>"}`.

| Code | HTTP | Meaning |
| --- | --- | --- |
| `no_file`, `bad_request` | 400 | No `video` field, no file selected, or no valid `video_id` |
| `unsupported_format` | 400 | Extension is not mp4, mov, avi, mkv or webm |
| `empty_file`, `not_a_video` | 400 | Zero-byte upload, or the file has no readable video stream |
| `bad_id`, `bad_name` | 400 | Malformed video id or evidence file name |
| `too_large` | 413 | Above the upload limit (`VERIMODAL_MAX_UPLOAD_MB`, default 500) |
| `not_found`, `result_missing` | 404 | Unknown id, nothing to delete, or the report file is gone |
| `not_ready`, `running`, `not_running` | 409 | Result requested while running; delete while running; cancel when nothing is running |
| `failed`, `cancelled` (the job state) | 422 | `GET …/result` for a job that did not complete |
| `method_not_allowed` | 405 | Wrong HTTP method |
| `save_failed`, `internal_error` | 500 | Server-side problem |

## Unified analysis (used by the interface)

| Method and path | Purpose |
| --- | --- |
| `POST /analyze` | Multipart form field `video` (or JSON `{"video_id": …}` to re-analyse an earlier upload). Validates and saves the upload, queues the job, returns **202** with `{"status": "accepted", "video_id": "<32 hex>", "original_filename", "file_size_bytes", "analysis": <status object>}`. |
| `GET /analysis/<id>/status` | `data` = `{state, progress, message, stages, error}`. `state` is `queued`, `running`, `completed`, `failed` or `cancelled`; `progress` is 0 to 100; `stages` is `[{id, label, status}]`. |
| `GET /analysis/<id>/result` | `data` = the result document (schema 2.0, below). 404 for an unknown id, 409 `not_ready` while running, 422 if the job failed or was cancelled. |
| `POST /analysis/<id>/cancel` | Requests cancellation (202). 409 `not_running` if nothing is running. |
| `DELETE /analysis/<id>` | Deletes the upload, extracted audio and all evidence images for that id. Refused with 409 `running` while the job is still running. |
| `GET /evidence/<id>/frame/<detected_frame_NNN.jpg>` | Annotated sampled frame (image/jpeg). |
| `GET /evidence/<id>/crop/<crop_frame_NNN_face_NN.jpg>` | Face crop used for scoring (image/jpeg). |
| `GET /evaluation` | `data` describes the stored evaluation report and the validation gate: `data.status` is `unvalidated` (no report), `insufficient` (report present but below the gate) or `validated`, with `validated` (bool), `reason`, `n_samples`, `metrics`, `dataset`. |
| `GET /model-status` | The visual model's loader state. Fields: `state` (see below), `available`, `loaded`, `mode` (`checkpoint` or `test-stub`), `engine` (`torch`, `onnxruntime` or `null` before the first load) and `engine_setting` (`auto`, `torch` or `onnx`), `dependencies` (`torch`, `timm`, `onnxruntime` as booleans), `checkpoint_present`, `checkpoint_path`, `checkpoint_size_bytes`, `checkpoint_size_matches_expected`, `checkpoint_info` (tensor counts, hashes and metadata once loaded), `compatibility` (shape comparison once checked), `settings` (input size, fake class index, mean, std, and where each came from, once loaded), `batch_size_last_used`, `load_error`, `unavailable_reason`, and `validation` (`status`, `validated`, `reason`, `metrics`). |
| `GET /health` | Not wrapped in `data`. Fields: `status`, `application`, `version`, `message`, `device` (`cpu`), `capabilities` (`ffmpeg`, `ffprobe`, `librosa`, `torch`, `timm`, `face_detector`), `visual_model` (`state`, `available`, `loaded`, `mode`, `checkpoint_present`, `checkpoint_size_matches_expected`, `unavailable_reason`, `validation`, `validation_reason`) and `audio_detector`. |

Typical use:

```bash
curl -F "video=@clip.mp4" http://127.0.0.1:5000/api/analyze
curl http://127.0.0.1:5000/api/analysis/<id>/status
curl http://127.0.0.1:5000/api/analysis/<id>/result
```

## Result schema 2.0

```jsonc
{
  "schema_version": "2.0",
  "video_id": "…",
  "media":   { "filename", "duration_seconds", "width", "height", "fps", "has_audio", "...": "..." },
  "fusion": {
    "verdict": "LIKELY_MANIPULATED | SUSPICIOUS | INCONCLUSIVE | LIKELY_GENUINE",
    "verdict_label": "…",
    "verdict_before_validation_cap": "…",
    "capped_by_validation": true,
    "evidence_strength": "insufficient | low | moderate | high",
    "headline_score": { "name", "value": null | 0-100, "unit": "percent", "calibrated": false, "note": "…" },
    "modalities": { "visual": {…, "used_in_verdict": true}, "audio": {…, "used_in_verdict": false},
                    "audio_visual": {…, "used_in_verdict": false} },
    "reasons": ["…"], "caveats": ["…"], "thresholds": {…}, "method": "…"
  },
  "visual": {
    "status": "completed | no_faces | model_unavailable | no_usable_faces | error",
    "video_fake_score": null | 0-100,
    "detection": { "detector", "total_faces_detected", "...": "..." },
    "frame_localization": {
      "type": "frame_level", "threshold": 50, "frames_analyzed", "frames_flagged",
      "frames": [ { "frame", "status", "annotated_filename", "average_fake_probability",
                    "faces_detected", "reason",
                    "faces": [ { "crop_filename", "classified", "fake_probability",
                                 "used_for_verdict", "track_id", "quality" } ] } ]
    },
    "timestamps": […], "predictions": […], "tracks": […], "skipped_crops": […],
    "model": { "architecture", "mode", "available", "validation", "settings": {…} },
    "limitations": ["…"]
  },
  "audio": { "status", "quality": { "quality_metrics", "quality_rating", "warnings" },
             "features": {…}, "deepfake_detector": { "available": false, "reason": "…" } },
  "audio_visual": { "status", "result", "interpretation", "best_correlation", "best_lag_ms",
                    "p_value", "face_coverage", "speech_seconds", "limitations": […] },
  "timings_seconds": {…}, "errors": […], "environment": {…}
}
```

`visual.model` carries `architecture`, `mode`, `state`, `available`, `unavailable_reason`,
`load_error`, `checkpoint_present`, `checkpoint_size_bytes`, `checkpoint_size_matches_expected`,
`validation` and, when a score was computed, `settings` with `engine`, `engine_note`, `sources` and
`weights_key` beside the preprocessing values. `state` is one of `ready`, `not_loaded`, `loading`,
`missing_dependencies`, `checkpoint_missing`, `checkpoint_unreadable`, `checkpoint_invalid`,
`checkpoint_incompatible`, `load_failed`, `test_stub`. Except for `ready` and `not_loaded` (and
`test_stub` in tests) no score is produced: `visual.video_fake_score` and
`fusion.headline_score.value` are `null`.

Rules clients must respect:

- `headline_score.value` is `null` when there is no visual score. Never display `null` as 0.
- `headline_score.calibrated` is `false`: the number is a model output, not a probability of being fake.
- `model.mode` equal to `test-stub` means the automated tests injected a fake classifier. Treat the
  result as plumbing output only. (The interface shows a danger alert in that case.)
- A score exists only if the checkpoint actually ran. `model.settings.engine` says which runtime
  produced it. An unvalidated model (`validation.validated: false`) can never yield
  `LIKELY_MANIPULATED` or `LIKELY_GENUINE`; look at `capped_by_validation`.
- `audio.deepfake_detector.available` is `false` unless a detector has been registered; no audio fake score exists otherwise.
- `audio` and `audio_visual` never change `fusion.verdict` (`used_in_verdict: false`).

## Legacy step endpoints (kept for compatibility)

`POST /upload-video`, `/inspect-video`, `/detect-faces`, `/extract-features`, `/analyze-visual`,
`/extract-audio`, `/extract-audio-features`, `/analyze-audio-quality`, `/classify-video`, and
`GET /video-frame/<id>/<filename>`. These are the original step-by-step routes. The interface no
longer uses them and they are not covered by the schema above; use `/analyze` for anything new.

## Configuration

All settings are environment variables prefixed `VERIMODAL_`; see
[`VeriModal-Backend/README.md`](../VeriModal-Backend/README.md#configuration).
