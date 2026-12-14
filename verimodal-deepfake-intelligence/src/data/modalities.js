import { ScanFace, AudioLines, Smile } from 'lucide-react';

/** The three signals the system reports on. Keys match the illustrative sample data. */
export const MODALITIES = {
  visual: {
    key: 'visual',
    label: 'Visual',
    fullLabel: 'Visual consistency',
    icon: ScanFace,
    blurb: 'Face crops scored by an Xception classifier, with frame-level flags.',
  },
  audio: {
    key: 'audio',
    label: 'Audio',
    fullLabel: 'Audio consistency',
    icon: AudioLines,
    blurb: 'Signal quality and acoustic features. No audio deepfake detector is bundled.',
  },
  lipSync: {
    key: 'lipSync',
    label: 'Lip-sync',
    fullLabel: 'Lip-sync consistency',
    icon: Smile,
    blurb: 'Preliminary check of mouth movement against speech energy (informational only).',
  },
};

export const MODALITY_ORDER = ['visual', 'audio', 'lipSync'];
