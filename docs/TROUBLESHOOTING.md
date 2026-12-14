# Troubleshooting (Windows first)

Start with `python scripts\check_environment.py` (inside the activated `venv`). It lists what is
missing. The interface header and `http://127.0.0.1:5000/api/health` report the same facts.

| Symptom | Likely cause and fix |
| --- | --- |
| `python` is not recognized | Reinstall Python 3.10 to 3.13 and tick "Add Python to PATH", or use `py -3.12 -m venv venv` |
| `setup_windows.bat`: "Run setup..." or `venv\Scripts\activate.bat` not found | Run `setup_windows.bat` from inside `VeriModal-Backend`; delete a half-created `venv` folder and run again |
| pip cannot find a `torch` build for your Python version | Use Python 3.12 (3.10 to 3.13 are targeted). Check the CPU index: <https://download.pytorch.org/whl/cpu>. PyTorch is optional: with only `onnxruntime` installed the application runs the same checkpoint through the ONNX engine (`VERIMODAL_INFERENCE_ENGINE=onnx`), but `scripts\validate_checkpoint.py` can then not do its PyTorch checks |
| `ffmpeg` / `ffprobe` not found | Install FFmpeg (for example `winget install Gyan.FFmpeg`), **open a new terminal**, check `ffmpeg -version`. Audio analysis and video probing need it |
| Setup says "MTCNN not installed" | Not an error. The OpenCV Haar detector is used (frontal faces only). To retry: `pip install -r requirements-mtcnn.txt` then `pip install --no-deps facenet-pytorch==2.6.0`. If `from facenet_pytorch import MTCNN` then fails, `pip uninstall facenet-pytorch` or set `VERIMODAL_FACE_DETECTOR=haar` |
| Header says "Backend not reachable" | Backend is not running or is on another port. Start `run_backend.bat`; open `http://127.0.0.1:5000/api/health`; if you changed the port set `VITE_API_BASE_URL` in `.env` and restart `npm run dev` |
| Browser console shows a CORS error | The page's origin is not allowed. Use `http://localhost:5173`, or set `VERIMODAL_CORS_ORIGINS` to your origin before starting the backend |
| Header says "Model checkpoint not found" | `models\xception_model.pt` does not exist. It is rebuilt from the archive parts: `python scripts\reconstruct_checkpoint.py` (never concatenate the parts with `copy /b`). See [MODEL_SETUP.md](MODEL_SETUP.md) |
| `reconstruct_checkpoint.py` says a volume is missing, corrupt, swapped or the output differs | It names the volume. Re-download all 24 `xception_model_10mb.part*.rar` files into `model_parts\` (the same folder, original names). It refuses to overwrite a different existing checkpoint; use `--replace` only if you mean it (the old file is kept as `.replaced-<hash>`) |
| Header says "Inference runtime not installed" | Neither PyTorch+timm nor `onnxruntime` is installed. `pip install -r requirements.txt` installs `onnxruntime`; `python scripts\check_environment.py` shows which engine is available |
| Header says the checkpoint is unreadable, invalid or incompatible | The file is damaged or is not this Xception model. Run `python scripts\inspect_checkpoint.py` (no PyTorch needed) and compare its SHA-256 with `032745b0e44a5dc9c6ab3b264de490a18ec79ac5de22811af93c98e3896d6ec9`; rebuild it if it differs. The application never edits the architecture to force a load and never falls back to another checkpoint |
| Header says "Visual model loaded, not validated" | Normal for the recovered checkpoint: no held-out evaluation exists yet, so verdicts are capped. This is not an error |
| Result says "Inconclusive" or "Suspicious" even for an obvious fake | Expected until the model is validated: verdicts are capped (see [ARCHITECTURE.md](ARCHITECTURE.md#validation-gate)). Run the evaluation |
| Genuine video scores high, fake video low | Probable inverted class order. Set `VERIMODAL_FAKE_CLASS_INDEX=0`, then confirm on a validation split ([EVALUATION.md](EVALUATION.md)) |
| "No faces detected" | The video has no clear frontal face, faces are too small (under 40 px), or only the Haar detector is active. This means *no visual evidence*, not "genuine". Try a clearer clip or install MTCNN |
| "Upload failed", HTTP 413 | File is over the limit (default 500 MB). Set `VERIMODAL_MAX_UPLOAD_MB` or trim the video |
| "Unsupported video format" | Use mp4, mov, avi, mkv or webm |
| Analysis is slow | Inference is CPU only (the Intel Arc GPU is not used). Shorter clips and fewer frames help: `VERIMODAL_MAX_FRAMES=12`. The model is loaded in the background at start-up; if you analyse immediately it may still be loading |
| Out of memory (most likely on an 8 GB machine) | Close other programs, use `VERIMODAL_BATCH_SIZE=2` (the default `0` already picks 1, 2, 4 or 8 from free memory) and `VERIMODAL_MAX_FRAMES=12`, analyse one video at a time, and set `VERIMODAL_MODEL_IDLE_UNLOAD_SECONDS=60` to release the model when idle. The 8 GB case has not been tested |
| Port 5000 already in use | `set VERIMODAL_PORT=5001` before `python app.py`, then put `VITE_API_BASE_URL=http://127.0.0.1:5001/api` in the interface's `.env` and restart `npm run dev` |
| `npm install` fails | Use Node.js 18 or newer (`node -v`); delete `node_modules` and `package-lock.json` only if the error says the lock file is corrupt |
| `pytest` skips 5 tests | They need face images: set `VERIMODAL_TEST_FACE_FRAMES` to a folder of `frame_*.jpg` files that show faces (then 0 are skipped). Two more tests skip themselves if `models\xception_model.pt` is absent. 135 tests are collected in total |
| `scripts\validate_checkpoint.py` warns that PyTorch checks did not run | PyTorch and `timm` are not installed in that environment. It ran the torch-free checks only; install them (`pip install torch torchvision timm`) and run it again for the authoritative checks, including the ONNX-versus-PyTorch comparison |

If something fails that is not listed here, copy the full terminal output (and the output of
`check_environment.py` and `/api/health`) when asking for help.
