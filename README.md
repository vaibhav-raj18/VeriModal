# VeriModal: multimodal media authenticity verification and deepfake localization

A university mini-project (UN Sustainable Development Goal 16: peace, justice and strong
institutions) that inspects a video, finds faces, scores sampled frames with an Xception
classifier, checks audio quality and audio-visual consistency, and shows **which frames were
flagged and why**. The web interface is branded "VeriModal Deepfake Intelligence".

> **Honest status.** This is a research prototype. The trained Xception checkpoint was recovered from
> the uploaded archive parts and **runs genuine inference** in this project, but it has **not** been
> evaluated on labelled data, so **no accuracy has been measured**, its class order and input size are
> unverified defaults, and the application deliberately refuses to say "Likely genuine" or "Likely
> manipulated" until an evaluation report for this exact checkpoint exists. The 90% accuracy figure in
> the project brief is a *target*, not a result. Nothing has yet been run on Windows. See
> [docs/LIMITATIONS.md](docs/LIMITATIONS.md) and [docs/TESTING.md](docs/TESTING.md).

## What it does

| Capability | State |
| --- | --- |
| Upload a video, run one analysis job, watch real progress, cancel it, delete the uploaded data | Working (tested end to end against a real Flask server, with the real checkpoint and with a test stub) |
| Face detection (MTCNN if installed, OpenCV Haar fallback), face tracks, face-quality checks | Working (Haar path tested; MTCNN path untested here) |
| Frame-level Xception scoring with annotated frames and face crops as evidence | **Runs the real checkpoint** end to end (ONNX Runtime engine verified; PyTorch engine not yet run); scores are **uncalibrated and unvalidated** |
| Frame localization: which sampled frames/faces were flagged | Working; this is frame/face-level, **not pixel-level** |
| Audio extraction and quality analysis (level, clipping, noise, silence, speech fraction) | Working |
| Audio deepfake detection | **Not available.** No trained audio detector exists in the project, so no audio fake score is ever produced |
| Audio-visual consistency (mouth motion vs speech energy) | Preliminary, informational, never changes the verdict |
| Transparent rule-based fusion with a validation gate | Working; every reason and caveat is listed |
| Model evaluation page driven by a measured report | Working; shows "no evaluation recorded" until you run the evaluation script |

## Repository layout

```
VeriModal-Backend/                Flask API (Python)
    app.py, config.py             entry point and all settings (VERIMODAL_* environment variables)
    routes/                       HTTP endpoints
    services/                     detection, classification, audio, fusion, evidence, jobs
    scripts/                      reconstruct_checkpoint.py, inspect_checkpoint.py, check_environment.py,
                                  validate_checkpoint.py, evaluate_model.py
    tests/                        automated tests (pytest)
    models/                       xception_model.pt is rebuilt here (ignored by Git)
    setup_windows.bat, run_backend.bat, run_tests.bat
model_parts/                      the checkpoint as 24 multi-volume RAR5 parts (rebuild with reconstruct_checkpoint.py)
verimodal-deepfake-intelligence/  React 18 + Vite interface
docs/                             architecture, API, model setup, evaluation, testing, troubleshooting, demo
```

## Quick start on Windows

You need: **Python 3.10 to 3.13** (tick "Add Python to PATH"), **FFmpeg** on PATH
(for example `winget install Gyan.FFmpeg`, then open a new terminal and check `ffmpeg -version`),
and **Node.js 18 or newer** for the interface. About 3 GB of free disk space is needed for the Python packages.
It runs on CPU only (no GPU is used, including the Intel Arc 130V). Target laptop: Windows 11, Intel Core Ultra 5 226V, 16 GB RAM, 477 GB storage. Memory use is bounded by design (limited frame sampling, batch size chosen from free RAM, model loaded once); one 10 s clip peaked at about 0.7 GB with the ONNX engine in the cloud build. **Timing and memory on the laptop have not been measured.**

**1. Backend (first time)**

```bat
cd VeriModal-Backend
setup_windows.bat
venv\Scripts\activate
python scripts\reconstruct_checkpoint.py
python scripts\check_environment.py
python scripts\validate_checkpoint.py
```

`setup_windows.bat` creates `venv`, installs the CPU build of PyTorch, `timm`, `onnxruntime` and the
requirements, and tries to install the optional MTCNN detector (failure there is not fatal).
`reconstruct_checkpoint.py` rebuilds `models\xception_model.pt` from the 24 parts in `model_parts\`
(do not just concatenate them) and verifies size and SHA-256. Without the checkpoint the backend still
starts; it reports the visual model as unavailable and produces no deepfake score.
Details: [docs/MODEL_SETUP.md](docs/MODEL_SETUP.md).

**2. Start the backend**

```bat
cd VeriModal-Backend
run_backend.bat
```

It listens on <http://127.0.0.1:5000>. Check <http://127.0.0.1:5000/api/health> in a browser.

**3. Start the interface** (second terminal)

```bat
cd verimodal-deepfake-intelligence
npm install
npm run dev
```

Open <http://localhost:5173>. The header shows whether the backend is reachable and whether the
visual model is available. If the backend runs somewhere else, copy `.env.example` to `.env` and set `VITE_API_BASE_URL`.

**4. Run the automated tests (optional)**

```bat
cd VeriModal-Backend
run_tests.bat
```

## Using it responsibly

The output is **decision support**, not proof. A high score does not prove manipulation and a low
score does not prove authenticity. Face-detection failure, poor video quality, heavy compression and
unusual people or lighting all change the result. Do not use it to accuse a person.

## Documentation

| Document | Content |
| --- | --- |
| [docs/MODEL_SETUP.md](docs/MODEL_SETUP.md) | Where the checkpoint goes, how to validate it, unverified assumptions |
| [docs/EVALUATION.md](docs/EVALUATION.md) | How to measure accuracy honestly and write the evaluation report |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Pipeline, fusion rules, validation gate, security and performance design |
| [docs/API.md](docs/API.md) | Endpoints and the result schema |
| [docs/TESTING.md](docs/TESTING.md) | What was tested and the recorded results (Passed / Failed / Blocked / Not tested), including what is **not** verified |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Common Windows problems |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | What the system cannot do |
| [docs/DEMO.md](docs/DEMO.md) | A demonstration script for a presentation |
| [VeriModal-Backend/README.md](VeriModal-Backend/README.md) | Backend details and configuration |
| [verimodal-deepfake-intelligence/README.md](verimodal-deepfake-intelligence/README.md) | Interface details |

## References

- Katamneni, V. S. and Rattani, A. (2024). *Contextual Cross-Modal Attention for Audio-Visual Deepfake Detection and Localization.* arXiv:2408.01532 (<https://arxiv.org/abs/2408.01532>). This is the research reference for the multimodal direction (title and authors checked against the arXiv page). This project does **not** reimplement that method and does not claim its results.
