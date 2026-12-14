# Demonstration script (about 8 minutes)

Goal: show a working pipeline and be open about what is and is not validated. Do not describe the
system as 90% accurate; say it is the target and that the evaluation is the next step.

## Before the demo

1. Checkpoint rebuilt once (`python scripts\reconstruct_checkpoint.py` in `VeriModal-Backend`; see
   [MODEL_SETUP.md](MODEL_SETUP.md)), backend running (`run_backend.bat`), interface running
   (`npm run dev`), browser at <http://localhost:5173>. The demo laptop (Windows 11, Core Ultra 5 226V,
   16 GB) runs inference on the CPU; the Arc GPU is not used. Do a full dry run on that laptop first:
   nothing here has been run on it yet.
2. Header shows "Backend online" and "Visual model loaded, not validated". That wording is correct:
   no held-out evaluation exists, so the verdict is capped at "Suspicious" or "Inconclusive". If it
   says the checkpoint is missing or the runtime is not installed, fix that before presenting.
3. Have two short clips ready (10 to 20 s, one clear face, with speech): one ordinary clip of someone
   you have permission to use, and, if you have one, a known manipulated clip from a dataset you may use.
4. Run `python scripts\check_environment.py` once beforehand and keep it open in a terminal.

## Flow

1. **Overview page (1 min).** Point at the live status list and the KPI cards that say "Not measured".
   Explain that nothing on screen is invented; figures appear only after a measured evaluation.
2. **Upload (1 min).** Go to Video Analysis, drop the ordinary clip, click "Analyze video". Narrate the
   real stages as they advance (probe, sample frames, detect faces, score, audio, consistency, fuse);
   show that Cancel works if time permits.
3. **Report overview (2 min).** Read the assessment banner: verdict, evidence strength, the
   *uncalibrated* score, reasons and caveats. If it says "capped by validation", explain why: the model
   has no recorded held-out evaluation, so the system refuses to be confident.
4. **Frames tab (1.5 min).** Open a flagged or high-scoring frame: annotated frame and the face crop
   that was scored. Say clearly that this is frame and face level localization, not pixel level.
5. **Audio and sync tab (1 min).** Show the audio quality measurements, "Audio deepfake detector: not
   available", and the preliminary consistency result with its limitations text.
6. **Model Evaluation page (1 min).** Show the empty state (or the measured report if you have run
   `evaluate_model.py` on a held-out set) and the explanation of the 90% target.
7. **Delete data (0.5 min).** Click "Delete uploaded data" to show that the upload and evidence are removed.

## Questions to expect

- *Is it a real model?* "Yes: the trained Xception checkpoint was recovered from the original
  archive, verified, and runs on every upload. A score is a real model output, but it is not evidence
  of accuracy until it has been evaluated." (Say which engine the report shows: ONNX Runtime unless
  PyTorch is installed.)
- *How accurate is it?* "We have not measured it yet. The checkpoint must be evaluated on held-out data
  with the provided script; until then the system limits itself to 'suspicious' or 'inconclusive'."
- *Why no audio fake score?* "There is no trained audio detector in the project; we report quality
  and a preliminary mouth-to-speech consistency estimate, and say so."
- *Can it prove a video is fake?* "No. It is decision support and lists its own limits."
- *What would improve it?* Evaluation and threshold selection on separate validation data, more
  diverse training data, a temporal model, and a real audio detector.
