import { DECISION_THRESHOLD } from '../data/samples.js';
import { MODALITY_ORDER } from '../data/modalities.js';
import { clamp, hashString, mulberry32 } from './format.js';

const VIDEO_EXTENSIONS = ['mp4', 'm4v', 'mov', 'webm', 'mkv', 'avi', 'ogv', 'mpg', 'mpeg', '3gp'];

/** `accept="video/*"` is only a hint, so double-check what was actually chosen. */
export function isVideoFile(file) {
  if (!file) return false;
  if (file.type && file.type.startsWith('video/')) return true;
  const ext = file.name.split('.').pop()?.toLowerCase();
  return !file.type && VIDEO_EXTENSIONS.includes(ext);
}

/** Build an ILLUSTRATIVE sample report. Nothing here inspects a video or runs a model. */
export function createReport({ profile, inputName }) {
  const duration = profile.metadata.duration;
  const segments = profile.segments.map((segment) => ({ ...segment }));

  return {
    id: `${profile.id}-${Date.now()}`,
    mode: 'illustrative-sample',
    generatedAt: new Date().toISOString(),
    input: { name: inputName, kind: 'sample' },
    profileId: profile.id,
    profileTitle: profile.title,
    verdict: profile.verdict,
    overallScore: profile.overallScore,
    decisionThreshold: DECISION_THRESHOLD,
    breakdown: { ...profile.breakdown },
    duration,
    segments,
  };
}

/**
 * Per-window consistency traces for the forensic timeline. These are derived
 * from the modality scores and the flagged segments (with seeded jitter), so
 * they illustrate where each signal dips; they are not measured values.
 */
export function buildTraces({ duration, segments, breakdown, seed, windows = 72 }) {
  const traces = {};
  MODALITY_ORDER.forEach((key) => {
    const rand = mulberry32(hashString(`${seed}:${key}`));
    const base = 0.5 + 0.38 * (breakdown[key] / 100);
    traces[key] = Array.from({ length: windows }, (_, i) => {
      const t = ((i + 0.5) / windows) * duration;
      const flagged = segments.some((s) => s.flagged.includes(key) && t >= s.start && t <= s.end);
      const value = flagged ? 0.1 + rand() * 0.2 : clamp(base + (rand() - 0.5) * 0.18, 0.2, 0.98);
      return { value, flagged };
    });
  });
  return traces;
}

export function filterSamples(samples, query, verdict = 'all') {
  const q = query.trim().toLowerCase();
  return samples.filter((sample) => {
    if (verdict !== 'all' && sample.verdict.toLowerCase() !== verdict) return false;
    if (!q) return true;
    return [sample.title, sample.fileName, sample.source, sample.verdict, sample.description]
      .join(' ')
      .toLowerCase()
      .includes(q);
  });
}

export function downloadJson(filename, data) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
