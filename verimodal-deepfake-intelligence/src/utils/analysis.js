import { SAMPLES, DECISION_THRESHOLD } from '../data/samples.js';
import { MODALITY_ORDER } from '../data/modalities.js';
import { clamp, hashString, mulberry32 } from './format.js';

const round1 = (n) => Math.round(n * 10) / 10;

const VIDEO_EXTENSIONS = ['mp4', 'm4v', 'mov', 'webm', 'mkv', 'avi', 'ogv', 'mpg', 'mpeg', '3gp'];

/** `accept="video/*"` is only a hint, so double-check what was actually chosen. */
export function isVideoFile(file) {
  if (!file) return false;
  if (file.type && file.type.startsWith('video/')) return true;
  const ext = file.name.split('.').pop()?.toLowerCase();
  return !file.type && VIDEO_EXTENSIONS.includes(ext);
}

/**
 * There is no model behind this prototype, so a local upload is mapped to one of
 * the predefined sample profiles. The mapping is deterministic: the same file
 * always produces the same demo report.
 */
export function pickProfileForFile(file) {
  return SAMPLES[hashString(`${file.name}:${file.size}`) % SAMPLES.length];
}

/** Build the report object shown in the UI (and exported as JSON). */
export function createReport({ profile, inputName, inputKind, actualDuration }) {
  const baseDuration = profile.metadata.duration;
  const useActual = inputKind === 'upload' && Number.isFinite(actualDuration) && actualDuration > 0;
  const duration = useActual ? actualDuration : baseDuration;
  const factor = duration / baseDuration;

  // An uploaded clip can be any length, so stretch the profile's segment times to fit it.
  const segments = profile.segments.map((segment) => {
    if (factor === 1) return { ...segment };
    const start = round1(segment.start * factor);
    const end = Math.min(duration, Math.max(round1(segment.end * factor), start + 0.1));
    return { ...segment, start, end };
  });

  return {
    id: `${profile.id}-${Date.now()}`,
    mode: 'demo',
    generatedAt: new Date().toISOString(),
    input: { name: inputName, kind: inputKind },
    profileId: profile.id,
    profileTitle: profile.title,
    simulatedFromProfile: inputKind === 'upload',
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
