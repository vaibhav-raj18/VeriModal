/**
 * Illustrative, fictional sample reports. Nothing here comes from a model or from
 * a real dataset clip: these are fixed examples used to show the report layout.
 *
 * Scores: `overallScore` and `breakdown.*` are authenticity scores on a 0-100
 * scale (higher = more authentic). Segment times are in seconds.
 * `spatial.box` is a percentage rectangle (x, y, w, h) inside the video frame.
 * `frequency` is the affected audio band in kHz, or null for visual-only findings.
 */

export const DECISION_THRESHOLD = 50;

export const SAMPLES = [
  {
    id: 'press-briefing',
    title: 'Press Briefing',
    fileName: 'Press_Briefing_Clip_01.mp4',
    source: 'Illustrative sample',
    description: 'One speaker at a lectern, medium close-up, indoor lighting.',
    verdict: 'MANIPULATED',
    overallScore: 14.2,
    breakdown: { audio: 22.5, visual: 18.0, lipSync: 9.4 },
    metadata: {
      duration: 42.6,
      resolution: '1280 × 720',
      frameRate: '25 fps',
      format: 'MP4 (H.264 / AAC)',
      sizeBytes: 19_300_000,
    },
    segments: [
      {
        id: 'press-briefing-1',
        start: 6.4,
        end: 11.8,
        type: 'Face-swap blending artifacts',
        confidence: 94.6,
        spatial: { label: 'Jaw line and lower face', box: { x: 33, y: 46, w: 34, h: 40 } },
        frequency: null,
        flagged: ['visual', 'lipSync'],
        note: 'A visible seam runs along the jaw, and skin texture differs from the surrounding face.',
      },
      {
        id: 'press-briefing-2',
        start: 27.1,
        end: 33.9,
        type: 'Synthetic voice (cloned speech)',
        confidence: 88.9,
        spatial: { label: 'Mouth region', box: { x: 40, y: 56, w: 20, h: 17 } },
        frequency: { low: 4.8, high: 7.9 },
        flagged: ['audio', 'lipSync'],
        note: 'High frequencies are unnaturally smooth, and mouth movement drifts away from speech onsets.',
      },
    ],
  },
  {
    id: 'campus-interview',
    title: 'Campus Interview',
    fileName: 'Campus_Interview_Real_02.mp4',
    source: 'Illustrative sample',
    description: 'Two-person interview shot handheld in a corridor, natural light.',
    verdict: 'AUTHENTIC',
    overallScore: 96.4,
    breakdown: { audio: 95.8, visual: 97.1, lipSync: 96.3 },
    metadata: {
      duration: 58.2,
      resolution: '1920 × 1080',
      frameRate: '30 fps',
      format: 'MP4 (H.264 / AAC)',
      sizeBytes: 41_700_000,
    },
    segments: [],
  },
  {
    id: 'broadcast-segment',
    title: 'Broadcast Segment',
    fileName: 'Broadcast_Segment_03.mp4',
    source: 'Illustrative sample',
    description: 'News-desk presenter, studio lighting, lower-third graphics on screen.',
    verdict: 'MANIPULATED',
    overallScore: 27.8,
    breakdown: { audio: 41.0, visual: 21.4, lipSync: 21.0 },
    metadata: {
      duration: 36.8,
      resolution: '1920 × 1080',
      frameRate: '29.97 fps',
      format: 'MP4 (H.264 / AAC)',
      sizeBytes: 24_200_000,
    },
    segments: [
      {
        id: 'broadcast-segment-1',
        start: 14.2,
        end: 22.7,
        type: 'Facial reenactment with lip-sync drift',
        confidence: 91.7,
        spatial: { label: 'Mouth and lower cheeks', box: { x: 31, y: 48, w: 38, h: 36 } },
        frequency: { low: 1.2, high: 3.6 },
        flagged: ['visual', 'audio', 'lipSync'],
        note: 'Expression transfer wobbles around the mouth, and formant energy shifts out of step with the lips.',
      },
    ],
  },
];

export const getSample = (id) => SAMPLES.find((s) => s.id === id) ?? null;
