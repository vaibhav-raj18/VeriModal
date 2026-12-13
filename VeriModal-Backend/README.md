# VeriModal backend

Flask API that runs the video authenticity analysis (CPU only). Start with the
[repository README](../README.md) for the overall picture and the Windows quick start.

## Install (Windows)

Requirements: Python 3.10 to 3.13, FFmpeg on PATH (`ffmpeg -version` must work).

```bat
setup_windows.bat        REM venv + CPU PyTorch + requirements + optional MTCNN
run_backend.bat          REM http://127.0.0.1:5000
run_tests.bat            REM pytest
```

Manual equivalent:

```bat
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
REM optional, see requirements-mtcnn.txt:
pip install -r requirements-mtcnn.txt
pip install --no-deps facenet-pytorch==2.6.0
python app.py
```

Linux or macOS: the same steps with `source venv/bin/activate`.

The checkpoint goes to `models/xception_model.pt` (see [../docs/MODEL_SETUP.md](../docs/MODEL_SETUP.md)).
The backend starts without it and reports the visual model as unavailable.

## Diagnostics

```bat
python scripts\check_environment.py     REM packages, FFmpeg, checkpoint presence (changes nothing)
python scripts\validate_checkpoint.py   REM loads and checks the checkpoint (needs torch + timm)
python scripts\evaluate_model.py crops <folder> --dataset "<name>" [--threshold 0.5] [--write-report]
```

## Configuration

Everything is an environment variable prefixed `VERIMODAL_` (set with `set NAME=value` before
`python app.py`). Out-of-range values are clamped to a safe range.

| Variable | Default | Meaning |
| --- | --- | --- |
| `HOST`, `PORT` | `127.0.0.1`, `5000` | Bind address. Keep loopback unless you add authentication |
| `DEBUG` | off | Flask debug mode. Do not enable on a shared machine |
| `CORS_ORIGINS` | localhost/127.0.0.1 on ports 5173, 5174, 4173 | Comma-separated allowed browser origins |
| `MAX_UPLOAD_MB` | 500 | Upload size limit |
| `DATA_DIR` | backend folder | Where `uploads/`, `processed/` and `models/` live |
| `MODEL_PATH` | `models/xception_model.pt` | Checkpoint location |
| `INPUT_SIZE` | 224 | Classifier input size (unverified; see MODEL_SETUP) |
| `FAKE_CLASS_INDEX` | 1 | Which output is "fake" (unverified; see MODEL_SETUP) |
| `FACE_CROP_MARGIN` | 0.0 | Extra context around the detected face box (fraction) |
| `BATCH_SIZE`, `TORCH_THREADS` | 8, min(4, cores) | CPU inference batching and threads |
| `MIN_FRAMES`, `MAX_FRAMES`, `SAMPLES_PER_SECOND` | 10, 24, 1.5 | Frame sampling |
| `FACE_DETECTOR` | auto | `auto`, `mtcnn` or `haar` |
| `DETECTION_MIN_CONFIDENCE` | 0.90 | MTCNN confidence cut |
| `MIN_DETECTABLE_FACE_PX`, `MIN_CLASSIFIABLE_FACE_PX` | 40, 64 | Smaller faces are dropped / not classified |
| `BLUR_THRESHOLD` | 20 | Laplacian variance below which a crop is "too blurry" |
| `FRAME_FLAG_THRESHOLD` | 50 | **Provisional** percent at which a frame is flagged |
| `FUSION_*` | see `config.py` | Verdict thresholds (provisional, not tuned on any data) |
| `VALIDATION_MIN_SAMPLES`, `VALIDATION_MIN_ACCURACY` | 100, 0.80 | Gate that lifts the verdict cap |
| `AV_*` | see `config.py` | Audio-visual consistency settings |
| `FFMPEG_TIMEOUT` | 300 s | Per FFmpeg call |

Do not change the fusion or flag thresholds to make results look better. If you change one for a
legitimate reason, choose it on a validation split and record why.

## Folder notes

- `uploads/` holds uploaded videos, `processed/<id>/` holds frames, crops, audio and the report for
  each job. Both are ignored by Git (new output only). **`processed/` already contains a few sample
  frames that were committed before the ignore rules existed; they show real people, so do not
  redistribute them and consider removing them before publishing the repository.**
- `compare_preprocessing.py` and `test_xception.py` are the original exploratory scripts, kept untouched.
  They are not part of the application or its tests.

## Tests

`run_tests.bat` or `python -m pytest tests -v`. To also run the face-pipeline tests, set
`VERIMODAL_TEST_FACE_FRAMES` to a folder containing `frame_*.jpg` images that show faces
(for example `processed\<an existing id>`). Those tests inject a *stub classifier*, so they check
plumbing and honesty rules, **not model accuracy**. Results: [../docs/TESTING.md](../docs/TESTING.md).
