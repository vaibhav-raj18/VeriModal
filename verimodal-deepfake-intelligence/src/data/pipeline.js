import { MODALITIES } from './modalities.js';

/** What the backend actually does, in the order it does it. */
export const PIPELINE = [
  {
    id: 'visual',
    title: 'Video processing and face detection',
    icon: MODALITIES.visual.icon,
    summary:
      'Validates the upload, reads its metadata, samples representative frames and detects faces in each one. Frames without a usable face are never treated as evidence of authenticity.',
    steps: [
      'Upload validation (type, size, readable streams)',
      'Metadata inspection with FFprobe and OpenCV',
      'Evenly spaced frame sampling (about 1.5 frames per second, 10 to 24 frames)',
      'Face detection with MTCNN, or OpenCV Haar Cascade if MTCNN is not installed',
      'Face cropping and quality checks (size, sharpness, partial faces)',
    ],
    output: 'Sampled frames, face crops and per-face quality flags',
  },
  {
    id: 'classification',
    title: 'Xception face classification',
    icon: MODALITIES.visual.icon,
    summary:
      'Scores each usable face crop with an Xception network. The score is a raw, uncalibrated model output. It is not the probability that the video is fake.',
    steps: [
      'Face crop preprocessing (resize and normalisation from the checkpoint settings)',
      'CPU inference in small batches',
      'Per-face fake score',
      'Approximate face tracking across sampled frames',
      'Video-level score from the most suspicious well-observed face track',
    ],
    output: 'Face-level scores and a video-level visual score',
  },
  {
    id: 'localization',
    title: 'Frame-level localization and evidence',
    icon: MODALITIES.visual.icon,
    summary:
      'Averages the scores of the usable faces in each frame and flags frames above a provisional threshold. Evidence images show detected face boxes. This is frame-level localization, not a pixel-level manipulation mask.',
    steps: [
      'Per-frame average of usable face scores',
      'Provisional flag threshold (not tuned on labelled data)',
      'Timestamps for every sampled frame',
      'Annotated evidence frames and face crops',
    ],
    output: 'Flagged frames with timestamps and annotated images',
  },
  {
    id: 'audio',
    title: 'Audio quality and acoustic features',
    icon: MODALITIES.audio.icon,
    summary:
      'Extracts the audio with FFmpeg and measures signal quality. No trained audio deepfake detector is bundled, so audio authenticity is reported as not assessed rather than guessed.',
    steps: [
      'Audio extraction to 16 kHz mono WAV',
      'Level, silence, clipping and noise-floor measurements',
      'MFCC, spectral and zero-crossing features (descriptive only)',
      'Detector status reported honestly (currently unavailable)',
    ],
    output: 'Audio quality report and detector availability',
  },
  {
    id: 'sync',
    title: 'Audio-visual consistency (preliminary)',
    icon: MODALITIES.lipSync.icon,
    summary:
      'Compares mouth-region motion with the speech-energy envelope and tests whether the alignment exceeds chance. It is informational and never changes the assessment.',
    steps: [
      'Mouth-region motion from the largest face',
      'Speech-energy envelope from the audio',
      'Cross-correlation over plus or minus 500 ms',
      'Circular-shift permutation test for significance',
    ],
    output: 'Synchrony detected, not detected, or not assessable',
  },
  {
    id: 'fusion',
    title: 'Transparent evidence fusion',
    icon: MODALITIES.visual.icon,
    summary:
      'Combines the findings with fixed, readable rules instead of invented weights. Until the visual model passes a held-out evaluation, the assessment is capped at Suspicious or Inconclusive.',
    steps: [
      'Visual evidence decides the assessment; audio and sync findings are reported as caveats',
      'Too little usable evidence gives Inconclusive',
      'Validation gate caps unvalidated results',
      'Reasons and caveats listed with every result',
    ],
    output: 'Assessment, evidence strength, reasons and caveats',
  },
];

/** Fallback labels, used until the backend reports its own stage list. */
export const BACKEND_STAGE_LABELS = {
  inspect: 'Inspecting video and sampling frames',
  faces: 'Detecting faces',
  visual: 'Classifying faces with Xception',
  audio: 'Extracting and analysing audio',
  av: 'Checking audio-visual consistency',
  fusion: 'Combining evidence',
  report: 'Writing report',
};
