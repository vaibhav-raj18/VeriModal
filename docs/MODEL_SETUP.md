# Model setup: the Xception checkpoint

VeriModal's visual detector is an Xception network (the architecture of `timm`'s `legacy_xception`,
2 output classes) whose weights come from one checkpoint file, `VeriModal-Backend/models/xception_model.pt`
(250,177,879 bytes). GitHub rejects a file that large, so the repository holds it as **24 multi-volume
RAR5 archive parts in `model_parts/`**, and the file itself is rebuilt locally and **ignored by Git**
(`**/*.pt`). This page explains how to rebuild it, what is known about it, and which assumptions
about it are still unverified.

## Status

| Item | Status |
| --- | --- |
| 24 volumes present in `model_parts/` (`xception_model_10mb.part01.rar` to `part24.rar`) | **Verified**: archive is complete, RAR5, *stored* (uncompressed), unencrypted, volume numbers 0 to 23 in sequence, every header CRC32 correct |
| Checkpoint rebuilt from the volumes | **Verified**: 250,177,879 bytes, CRC32 `d2e79e2a` (matches the archive's own whole-file CRC), SHA-256 `032745b0e44a5dc9c6ab3b264de490a18ec79ac5de22811af93c98e3896d6ec9`, all 750 entries of the zip container pass CRC32. A second extraction was byte-identical to the first. |
| Same size as the owner's original in Google Drive (250,177,879 bytes) | **Matches.** The Drive connector exposes no checksum, so the Drive original was *not* compared byte for byte. |
| Contents | PyTorch zip checkpoint with `epoch` (10), `model_state` (276 tensors, 236 float32 + 40 int64 `num_batches_tracked`) and `optimizer_state` (AdamW, training only, ignored at inference). No `module.` prefix. All weights finite. |
| Fits the Xception architecture | **Verified against VeriModal's reference spec** (names, shapes, order: 0 missing, 0 unexpected, 0 mismatched). The spec was checked against timm's `legacy_xception` source. Loading it into real `timm` has **not** been done in the cloud build (PyTorch cannot be installed there); `scripts\validate_checkpoint.py` does that on your laptop. |
| Output classes | 2 (`fc.weight` is 2 x 2048) |
| Loads and runs in the application | **Verified** with the ONNX Runtime engine (see below): state `ready`, forward pass finite. **PyTorch engine: not tested** (not installable in the cloud build). |
| Class order (which output is "fake") | **Unverified.** Not stored in the file. Default: index 1 = fake. |
| Input size | **Unverified.** Not stored in the file. Default: 224. |
| Normalisation | Default ImageNet mean/std. **Indicative support only** (see "What the file itself suggests"). |
| Accuracy | **Not measured.** No labelled dataset has been evaluated. No accuracy figure exists for this checkpoint in this project. |

Until an evaluation report for *this exact checkpoint and these settings* exists, the application runs
in **unvalidated** mode: it shows a visual score and per-frame evidence, but never says "Likely
genuine" or "Likely manipulated" (see [ARCHITECTURE.md](ARCHITECTURE.md#validation-gate)).

## 1. Rebuild the checkpoint (Windows)

The 24 volumes are one archive. **Do not concatenate them with `copy /b`**: RAR headers sit between
the pieces, so the result would be corrupt. Use either option.

**Option A: the included script (nothing to install beyond Python)**

```bat
cd VeriModal-Backend
python scripts\reconstruct_checkpoint.py
```

It reads `..\model_parts`, checks every volume and every header, writes
`models\xception_model.pt`, and verifies the size, CRC32, SHA-256 and zip entries. Expected output
ends with the size `250,177,879 bytes` and the SHA-256 shown above. Useful flags: `--list` (check
the volumes only, write nothing), `--json report.json`, `--replace` (see below).

It **never overwrites a different existing file**. If `models\xception_model.pt` exists and differs, it
stops. With `--replace` the old file is kept as `xception_model.pt.replaced-<hash>`.

**Option B: 7-Zip or WinRAR.** Right-click `xception_model_10mb.part01.rar` and extract. All 24 volumes must be in the same folder. Then compare the SHA-256 (`certutil -hashfile models\xception_model.pt SHA256`) with the value above.

To keep the file elsewhere, set `VERIMODAL_MODEL_PATH` to the full path before starting the backend.
Do not use the backup checkpoints (`xception_model_base_backup.pt`, `xception_model_custom.pt`); the
application loads only this one path and never falls back to another file.

## 2. Check it

```bat
cd VeriModal-Backend
venv\Scripts\activate
python scripts\inspect_checkpoint.py       REM no PyTorch needed: contents, shapes, finite weights
python scripts\check_environment.py        REM which engine is available
python scripts\validate_checkpoint.py      REM authoritative checks when PyTorch + timm are installed
```

`validate_checkpoint.py` prints `[ OK ]`, `[WARN]` or `[FAIL]` for each of: file size, SHA-256,
`torch.load(..., weights_only=True)`, where the weights live and which metadata keys exist, key match
with `timm.create_model("legacy_xception", num_classes=2)`, a forward pass with finite outputs,
preprocessing equal to a torchvision pipeline, the application's own loader, and, if `onnxruntime` is
also installed, **whether the ONNX engine reproduces PyTorch's logits for this checkpoint**. Without
PyTorch it runs the torch-free checks and says plainly which authoritative checks did not run.
`--images <folder of face crops>` adds a sensitivity report (how predictions change with
preprocessing or class order). That shows how fragile the model is; it **cannot** say which choice is
correct. `--json file.json` saves the report.

## 3. Inference engines

| Engine | When used | Status |
| --- | --- | --- |
| `torch` (PyTorch + timm) | Default whenever both are installed | Code path covered by tests with *fake* torch/timm modules. **Not run with real PyTorch in the cloud build.** |
| `onnxruntime` | Used if PyTorch/timm are missing, or `VERIMODAL_INFERENCE_ENGINE=onnx` | **Runs the real checkpoint.** VeriModal builds the ONNX graph itself from the checkpoint weights. Compared with an independent float64 NumPy implementation of the same architecture on the real weights: max relative logit difference about 3e-6, identical predictions. **Not yet compared with PyTorch/timm.** |

`VERIMODAL_INFERENCE_ENGINE=auto|torch|onnx` selects the engine (default `auto`). The engine in use is
shown in the interface and in every result (`model.settings.engine`). An evaluation made with one engine
is not accepted as validation for the other.

On the laptop, run `python scripts\validate_checkpoint.py` once with PyTorch, timm and onnxruntime
installed; its "ONNX engine parity" line settles the comparison. Both engines are CPU-only; GPU
acceleration (including the Intel Arc 130V) is neither used nor tested.

## 4. What the file itself suggests (indicative, not proof)

* **Normalisation.** timm's own pretrained Xception uses mean = std = 0.5 at 299 px; the repository's
  scripts use ImageNet mean/std at 224 px. The checkpoint's first batch-norm layer stores the
  activation statistics it saw in training. On 17 face crops from one test video, the variance of the
  first convolution's output relative to the stored `bn1.running_var` was 0.90 with ImageNet
  normalisation, 0.18 with mean = std = 0.5, and 0.05 with no normalisation. That favours ImageNet-style
  scaling. It does **not** identify the input size (224 and 299 gave the same ratio) or the class order,
  and it used few, unrelated images.
* **Resizing matters.** On the same 17 crops (46 to 120 px, enlarged to 224 px), swapping the resize
  method changed the model's fake probability by up to 0.10 (OpenCV bilinear), 0.40 (bicubic) and 0.83
  (area), flipping 0, 1 and 3 of 17 faces across the 0.5 line. The application uses PIL bilinear, the
  same as the repository's own scripts. Whether the training pipeline did the same is unknown, which is
  one more reason no score is trusted before an evaluation.

## 5. Settle the open assumptions with labelled data

| Setting | Default | Why it is uncertain |
| --- | --- | --- |
| `VERIMODAL_FAKE_CLASS_INDEX` | `1` | Training with torchvision's `ImageFolder` sorts folders alphabetically, so `fake` becomes class 0 and `real` class 1. If that is how this checkpoint was trained, the default is **inverted**. An earlier symptom (genuine videos scoring high, manipulated videos low) is consistent with that, but is not proof. |
| `VERIMODAL_INPUT_SIZE` | `224` | Xception is commonly trained at 299 px. The training size of this checkpoint is not recorded. |
| `VERIMODAL_FACE_CROP_MARGIN` | `0.0` | The crop tightness used in training is unknown. |

If the checkpoint stores `class_to_idx`/`input_size`-style metadata the loader uses it in preference to
the defaults; this one stores none. Follow [EVALUATION.md](EVALUATION.md): evaluate on a **validation**
split with the defaults, then change one setting at a time, keep the combination that works on
validation, and only then run once on the untouched **test** split. `evaluate_model.py` warns when AUC
is below 0.4 (the signature of an inverted class order). Never choose a setting by looking at the
test split, never reverse labels because one sample looks wrong, and never change the decision
threshold to make a result look better.

## 6. What the application shows

| `visual_model.state` | Meaning | What the interface says |
| --- | --- | --- |
| `ready` / `not_loaded` | Checkpoint present and loadable | "Visual model loaded, not validated" (or "validated" once an evaluation matches) |
| `loading` | Background load in progress | "Model is loading" |
| `checkpoint_missing` | File absent | "Model checkpoint not found", with the rebuild command |
| `missing_dependencies` | Neither PyTorch+timm nor onnxruntime installed | "Inference runtime not installed" |
| `checkpoint_unreadable` / `checkpoint_invalid` | Not a readable PyTorch checkpoint | Names the problem; points to `inspect_checkpoint.py` |
| `checkpoint_incompatible` | Names/shapes do not fit Xception (for example a different class count) | Explains the mismatch; never edits the architecture to force a load |
| `load_failed` | Anything else | Shows the reason |
| `test_stub` | Automated tests only (`VERIMODAL_ENABLE_TEST_HOOKS=1`) | "Test stub active (not a real model)" |

In every unavailable state no deepfake score is produced, faces are still detected and shown, and the
assessment is "Inconclusive". The verdict cap is lifted only when `models/evaluation_report.json` has
at least 100 samples, accuracy of at least 0.80, no label-mapping warning, **and** was made for this
checkpoint (SHA-256) with the same input size, class index, normalisation and engine.

## Security notes

- Both loaders refuse to run code stored in the checkpoint: PyTorch uses `weights_only=True`; the
  ONNX path uses an allow-listed reader (`services/checkpoint_reader.py`) that rejects any pickle
  global outside a short list of tensor-rebuilding functions. A test feeds it a hostile pickle.
- The checkpoint is ignored by Git (`**/*.pt`, `**/*.pth`, `**/*.ckpt`). Do not force-add it. The
  `model_parts/` archive is tracked; keep the repository private, and do not share a public link to the
  checkpoint or the parts to make downloading easier.
