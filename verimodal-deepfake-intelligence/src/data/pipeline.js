
import { MODALITIES } from './modalities.js';

export const PIPELINE = [
  {
    id: 'visual',
    title: 'Video processing and face detection',
    icon: MODALITIES.visual.icon,
    summary:
      'Processes the uploaded video, extracts representative frames and detects facial regions for further analysis.',
    steps: [
      'Video metadata inspection',
      'Representative frame extraction',
      'Face detection using OpenCV Haar Cascade',
      'Face crop extraction',
      'Visual feature measurement',
    ],
    output: 'Extracted frames, face crops and visual features',
  },
  {
    id: 'classification',
    title: 'AI-based deepfake classification',
    icon: MODALITIES.visual.icon,
    summary:
      'Uses a pretrained Xception classifier to estimate whether detected face crops contain signs associated with manipulated media.',
    steps: [
      'Face crop preprocessing',
      'Image resizing and normalization',
      'Xception model inference',
      'Real and fake probability estimation',
      'Video-level score aggregation',
    ],
    output: 'Face-level predictions and an aggregated video assessment',
  },
  {
    id: 'localization',
    title: 'Frame-level suspicious content identification',
    icon: MODALITIES.visual.icon,
    summary:
      'Groups face classification results by sampled frame and flags frames whose average fake score crosses the configured threshold.',
    steps: [
      'Grouping predictions by frame',
      'Calculating average frame-level scores',
      'Applying the suspicious-frame threshold',
      'Identifying flagged frames',
      'Displaying annotated frame images',
    ],
    output: 'Frame-level scores and potentially suspicious frames',
  },
  {
    id: 'audio',
    title: 'Audio quality and feature analysis',
    icon: MODALITIES.audio.icon,
    summary:
      'Extracts the audio track separately and examines acoustic characteristics without performing speech-to-video synchronization.',
    steps: [
      'Audio track extraction',
      'Audio quality assessment',
      'MFCC feature extraction',
      'RMS energy analysis',
      'Spectral and zero-crossing analysis',
    ],
    output: 'Audio quality metrics and acoustic features',
  },
];

/** Labels shown while a demo analysis is running (one per simulated step). */
/** Labels for the actual backend processing pipeline. */
export const ANALYSIS_STAGES = [
  'Uploading video',
  'Inspecting video and extracting frames',
  'Detecting faces',
  'Extracting visual features',
  'Running Xception classification',
  'Extracting audio',
  'Extracting acoustic features',
  'Analyzing audio quality',
];
