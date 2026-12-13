# Model setup: the Xception checkpoint

VeriModal's visual detector is an Xception network (`timm`'s `legacy_xception`, 2 output classes) that
loads its weights from a single checkpoint file. **The checkpoint is not in this repository** (it is
about 239 MB and is ignored by Git on purpose). This page explains where it goes, how to check it,
and which assumptions about it are still unverified.

## Status at the time of writing

| Item | Status |
| --- | --- |
| Checkpoint located in the owner's Google Drive (`xception_model.pt`, 250,177,879 bytes = 238.59 MiB, private) | Found |
| Checkpoint copied into `VeriModal-Backend/models/` | **Blocked.** The Drive connector available while this work was done can only return a file as inline base64 text (about 334 MB) and has no way to write it to disk, so it was deliberately not called. Nothing was substituted: no random weights, no other checkpoint. |
| Checkpoint loads and fits the architecture | **Not tested** (needs the file) |
| Real inference on real faces | **Not tested** |
| Class order (which output is "fake") | **Unverified** |
| Preprocessing (input size, normalization, face-crop margin) | **Unverified** |
| Accuracy | **Not measured.** No accuracy figure exists for this checkpoint in this project. |

Until the checkpoint is validated and evaluated, the application runs in an honest **unvalidated**
mode: it can show a visual score and per-frame evidence, but it never says "Likely genuine" or
"Likely manipulated" (see [ARCHITECTURE.md](ARCHITECTURE.md#validation-gate)).

## 1. Put the file in place (Windows)

The checkpoint must **not** be made public (for example by sharing the Drive link with "anyone")
just to download it. Download it while signed in to your own account, then copy it:

```bat
cd VeriModal-Backend
copy "C:\Users\<you>\Downloads\xception_model.pt" models\xception_model.pt
```

The expected location is `VeriModal-Backend\models\xception_model.pt`. To keep it elsewhere, set
`VERIMODAL_MODEL_PATH` to the full path before starting the backend.

Do not copy the backup checkpoints (`xception_model_base_backup.pt`, `xception_model_custom.pt`)
unless you have a specific reason; the application loads only the path above and never falls back
to another file.

## 2. Run the diagnostic

Activate the backend's virtual environment (created by `setup_windows.bat`) and run:

```bat
cd VeriModal-Backend
venv\Scripts\activate
python scripts\check_environment.py
python scripts\validate_checkpoint.py
```

`validate_checkpoint.py` performs these checks and prints `[ OK ]`, `[WARN]` or `[FAIL]` for each:

1. The file exists and its size equals the Drive original (250,177,879 bytes). A different size usually means an interrupted download.
2. SHA-256 of the file. Record it so you can later tell whether two copies are identical.
3. The file loads with `torch.load(..., weights_only=True)` (it never executes pickled code).
4. Where the weights live inside the file and which metadata keys it stores (for example class names or input size).
5. The weights fit `legacy_xception` with 2 outputs: missing and unexpected keys are listed.
6. A forward pass on CPU produces finite outputs.
7. With `--images <folder of face crops>`: how the predicted probability changes when preprocessing or class order is changed. This shows how sensitive the model is; it **cannot** tell you which choice is correct.

Add `--json checkpoint_report.json` to save the report. If the script exits with `FAILED`, copy its
output when asking for help.

## 3. Settle the two assumptions with labelled data

Two settings are assumptions inherited from the original code. They are configurable and must be
confirmed with labelled data before any score is trusted:

| Setting | Default | Why it is uncertain |
| --- | --- | --- |
| `VERIMODAL_FAKE_CLASS_INDEX` | `1` | Training with torchvision's `ImageFolder` sorts folders alphabetically, so `fake` becomes class 0 and `real` class 1. If that was how this checkpoint was trained, the default is **inverted**. An earlier symptom (genuine videos scoring high, manipulated videos low) is consistent with that, but is not proof. |
| `VERIMODAL_INPUT_SIZE` | `224` | Xception is usually trained at 299 px. The training size of this checkpoint is not recorded anywhere in the repository. |
| `VERIMODAL_FACE_CROP_MARGIN` | `0.0` | The crop tightness used in training is unknown. |

If the checkpoint stores `class_names`/`input_size`-style metadata, the loader uses it in preference
to the defaults, and `validate_checkpoint.py` shows what it found.

How to settle them: follow [EVALUATION.md](EVALUATION.md). Evaluate on a **validation** split with the
defaults, then with one setting changed at a time, and keep the combination that works on validation.
`evaluate_model.py` warns when AUC is below 0.4 (the signature of an inverted class order). Only then
run once on the untouched **test** split and report that number.

Never pick a setting by looking at the test split, and never change the decision threshold to make a
result look better.

## 4. What changes once it works

After `models/xception_model.pt` is present the backend's `/api/health` reports
`visual_model.available: true` and the interface shows "Visual model ready", still marked
**unvalidated** until an evaluation report is written. The cap on verdicts is lifted only when
`models/evaluation_report.json` exists with at least 100 samples and accuracy of at least 0.80,
measured by `evaluate_model.py --write-report` with no label-mapping warning.

## Security notes

- The checkpoint is loaded with `weights_only=True`, so a tampered file cannot run code on load.
- It is ignored by Git (`**/*.pt`, `**/*.pth`, `**/*.ckpt`). Do not force-add it.
- Do not share the checkpoint's Drive link publicly to make downloading easier.
