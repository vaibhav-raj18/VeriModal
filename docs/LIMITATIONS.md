# Limitations

Read this before presenting or relying on any result.

## Model and accuracy

- **No accuracy has been measured.** The 90% academic target is a goal. The Xception checkpoint has not
  been loaded, validated or evaluated inside this repository's build environment.
- **The checkpoint is unverified in three ways:** which output is "fake", which input size and
  normalization it was trained with, and how tightly faces were cropped. All three are configurable
  assumptions ([MODEL_SETUP.md](MODEL_SETUP.md)).
- **Until an evaluation report exists the verdict is capped.** The system will say "Suspicious" or
  "Inconclusive", never "Likely genuine" or "Likely manipulated".
- A single image-level CNN generalizes poorly to manipulation methods and compression styles it did not
  see in training. Strong results on one dataset do not carry over to videos found online.
- The headline number is **uncalibrated**. 70% does not mean "70% likely fake".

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
  rules; do not redistribute them.

## Engineering gaps

- The interface was verified with React 19 and stub packages, not the pinned React 18 dependencies or a
  real `vite build`.
- The Windows batch files, the MTCNN path and the `librosa` path were not executed in the build
  environment. CPU time and memory on the 8 GB target are unmeasured.
- Fusion thresholds (70/30/50 percent, flagged fractions) and the frame flag threshold (50 percent) are
  provisional engineering defaults, not tuned on data.
- The original illustrative benchmark tables and ablation figures were **removed** because they were
  not measurements and described a lip-sync fusion model that is not implemented here.
