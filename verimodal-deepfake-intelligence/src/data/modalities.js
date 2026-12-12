import { ScanFace, AudioLines, Smile } from 'lucide-react';

/** The three signals the detector looks at. Keys match the report/segment data. */
export const MODALITIES = {
  visual: {
    key: 'visual',
    label: 'Visual',
    fullLabel: 'Visual consistency',
    icon: ScanFace,
    blurb: 'Facial texture, blending boundaries and frame-to-frame stability.',
  },
  audio: {
    key: 'audio',
    label: 'Audio',
    fullLabel: 'Audio consistency',
    icon: AudioLines,
    blurb: 'Spectral detail, voice characteristics and acoustic coherence.',
  },
  lipSync: {
    key: 'lipSync',
    label: 'Lip-sync',
    fullLabel: 'Lip-sync consistency',
    icon: Smile,
    blurb: 'Whether mouth movement lines up with the speech that is heard.',
  },
};

export const MODALITY_ORDER = ['visual', 'audio', 'lipSync'];
