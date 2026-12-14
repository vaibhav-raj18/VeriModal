# Limitations

Read this before presenting or relying on any result.

## Model and accuracy

- **No accuracy has been measured.** The 90% academic target is a goal, not a result. No labelled
  dataset has been evaluated, so there is no accuracy, precision, recall, F1 or AUC for this
  checkpoint in this project. The model's scores are real outputs of the recovered checkpoint, but a
  score is not evidence of anything until it has been measured against labelled data.
- **The checkpoint was recovered and checked, not validated.** It was rebuilt from the 24 archive
  volumes (250,177,879 bytes, SHA-256 `032745b0e44a5dc9c6ab3b264de490a18ec79ac5de22811af93c98e3896d6ec9`)
  and its tensors match the Xception architecture. Its size equals the owner's Google Drive original;
  it was **not** compared byte for byte with that original. See [MODEL_SETUP.md](MODEL_SETUP.md).
- **Three things about the checkpoint are unverified:** which output is "fake" (default: index 1),
  which input size it was trained with (default: 224), and which normalisation (default: ImageNet
  mean/std) and how tightly faces were cropped. None of them is stored in the file. They are
  configurable assumptions. A weak consistency check on 17 face crops from one video favoured ImageNet
  scaling; it is indicative only and says nothing about input size or class order.
- **Until an evaluation report exists for this exact checkpoint and these settings, the verdict is
  capped.** The system says "Suspicious" or "Inconclusive", never "Likely genuine" or "Likely
  manipulated".
- **PyTorch/timm has not been run on this checkpoint.** Real inference was run through the ONNX
  Runtime engine, whose graph reproduces an independent NumPy implementation of the same architecture
  to about 1e-6 relative error. It has **not** been compared with PyTorch or timm; the comparison is
  built into `scripts\validate_checkpoint.py` and has to be run on a machine that has PyTorch.
- A single image-level CNN generalizes poorly to manipulation methods and compression styles it did not
  see in training. Strong results on one dataset do not carry over to videos found online.
- The headline number is **uncalibrated**. 70% does not mean "70% likely fake".
- Scores are sensitive to preprocessing. On 17 face crops, swapping the resize method changed
  individual probabilities by up to 0.1 (OpenCV bilinear, no prediction flipped), up to 0.4 (cubic, 1 of
  17 flipped) and up to 0.8 (area, 3 of 17 flipped), so a model evaluated with one pipeline and served with another can be wrong.

## What is not implemented

- **No audio deepfake detector.** Audio is analysed for quality only. No "fake voice" score is produced
  or implied. Adding one requires a trained model and labelled audio data.
- **Audio-visual consistency is preliminary.** It relates mouth movement to speech energy with a
  permutation test. It is informational, is not validated against labelled lip-sync fakes, and never
  changes the verdict. It needs a visible talking face and at least 3 s of speech.
- **No pixel-level localization.** Localization means which sampled frames and which faces were
  flagged. There are no manipulation masks or heatmaps.
- **No temporal model.** Frames are scored independently and aggregated per face track; frame-to-frame
  inconsistencies are not modelled.
- **No training or dataset-preparation pipeline.** The repository evaluates a given checkpoint
  (`scripts\evaluate_model.py`) but does not train one.
- There is no multi-user system, authentication or database. It is a local, single-user prototype.

## Conditions that make results unreliable

Small or blurry faces, heavy compression, low light, strong head turns, occlusion (masks, hands),
cartoon or stylized faces, very short clips, several people overlapping, and video where only part of
the face is visible. The report lists quality warnings and skipped crops; a "no faces" outcome means no
visual evidence, not authenticity. The Haar fallback finds frontal faces only.

## Privacy and misuse

- Uploaded videos and generated frames/crops stay on the machine until "Delete uploaded data" is used.
  Nothing is sent elsewhere. The backend has no authentication, so keep it on `127.0.0.1`.
- Do not use the output to accuse, expose or target an individual. It is decision support, not proof.
- `VeriModal-Backend/processed/` contains a few sample frames of real people that predate the ignore
  rules; do not redistribute them, and consider removing them before the repository is shared.
- The model weights are deliberately not in Git as a single file. The 24 archive parts in
  `model_parts/` are committed to the private branch, so keep the repository private; do not publish
  the parts or the rebuilt `.pt`.

## Engineering gaps

- **The interface has not been built with the pinned React 18 / Vite dependencies.** `npm install` is
  blocked in the build environment (no network, no npm cache), so `npm run build` has **not** been run
  there. What was done instead: 11 unit tests, a static no-mock audit, a React 18 API scan and a
  browser test against the real backend using React 19 with stub packages. None of that is a Vite
  production build. Run `npm run build` on the laptop.
- **Nothing was run on Windows.** The batch files, the Windows branches of the resource checks, the
  checkpoint rebuild on Windows, `npm`, PyTorch, MTCNN and the `librosa` path were not executed in the
  build environment.
- **Target machine and timing.** The demo laptop is Windows 11 with an Intel Core Ultra 5 226V,
  16 GB RAM, an Intel Arc 130V GPU and 477 GB storage. Inference is **CPU only**: the application does
  not use the Arc GPU and GPU acceleration has not been tested or claimed. Timings measured on a
  2-vCPU, 8 GB Linux build container (about 0.035 s per face, about 0.5 GB of memory with the model
  loaded, a 10 s clip in about 3.7 s) are not measurements of the laptop. An 8 GB Windows machine
  should work with a smaller batch size but was not tested.
- Fusion thresholds (70/30/50 percent, flagged fractions) and the frame flag threshold (50 percent) are
  provisional engineering defaults, not tuned on data.
- The original illustrative benchmark tables and ablation figures were **removed** because they were
  not measurements and described a lip-sync fusion model that is not implemented here.
