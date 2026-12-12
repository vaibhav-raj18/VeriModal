import { MODALITY_ORDER } from './modalities.js';

/**
 * AUC and accuracy come from the project specification.
 * pAUC, EER and AP@50 are illustrative placeholders so the table has the full
 * set of columns; replace them with real figures when you have them.
 * Accuracy and EER are percentages, the rest are 0-1.
 */
export const DATASETS = [
  { id: 'fakeavceleb', name: 'FakeAVCeleb', auc: 0.989, accuracy: 97.9, pauc: 0.967, eer: 2.1, ap50: 0.981 },
  { id: 'lav-df', name: 'LAV-DF', auc: 0.958, accuracy: 93.2, pauc: 0.921, eer: 6.8, ap50: 0.942 },
  { id: 'tvil', name: 'TVIL', auc: 0.942, accuracy: 94.7, pauc: 0.903, eer: 5.3, ap50: 0.929 },
  { id: 'av-deepfake1m', name: 'AV-Deepfake1M', auc: 0.979, accuracy: 96.8, pauc: 0.951, eer: 3.2, ap50: 0.968 },
];

export const METRICS = [
  {
    key: 'auc',
    label: 'AUC',
    name: 'Area under the ROC curve',
    better: 'higher',
    definition:
      'The chance that a randomly chosen fake clip scores as more suspicious than a randomly chosen real one. 1.0 is a perfect ranking, 0.5 is guessing.',
  },
  {
    key: 'accuracy',
    label: 'Accuracy',
    name: 'Classification accuracy',
    better: 'higher',
    definition: 'Share of clips labelled correctly (real or fake) at the chosen decision threshold.',
  },
  {
    key: 'pauc',
    label: 'pAUC',
    name: 'Partial AUC',
    better: 'higher',
    definition:
      'ROC area measured only where the false-positive rate is low. It rewards detectors that stay accurate without raising many false alarms.',
  },
  {
    key: 'eer',
    label: 'EER',
    name: 'Equal error rate',
    better: 'lower',
    definition:
      'The error rate at the threshold where false accepts and false rejects are equal.',
  },
  {
    key: 'ap50',
    label: 'AP@50',
    name: 'Average precision at 50',
    better: 'higher',
    definition:
      'Average precision of localised segments, counting a prediction as correct when it overlaps a labelled fake segment by at least 50%.',
  },
];

/** Modality ablation: AUC and accuracy for each combination of signals. */
export const ABLATION = [
  { id: 'visual-lip', label: 'Visual + Lip', modalities: ['visual', 'lipSync'], auc: 0.814, accuracy: 73.6 },
  { id: 'lip-audio', label: 'Lip + Audio', modalities: ['lipSync', 'audio'], auc: 0.924, accuracy: 82.3 },
  { id: 'visual-audio', label: 'Visual + Audio', modalities: ['visual', 'audio'], auc: 0.955, accuracy: 93.9 },
  { id: 'full', label: 'Full Multimodal', modalities: [...MODALITY_ORDER], auc: 0.989, accuracy: 97.9, full: true },
];

const full = ABLATION.find((row) => row.full);
const bestPair = ABLATION.filter((row) => !row.full).reduce((best, row) => (row.auc > best.auc ? row : best));

/** Headline numbers for the overview KPI cards, derived from the tables above. */
export const SUMMARY = {
  bestAuc: Math.max(...DATASETS.map((d) => d.auc)),
  accuracy: full.accuracy,
  modalities: MODALITY_ORDER.length,
  datasets: DATASETS.length,
  bestDataset: DATASETS.reduce((best, d) => (d.auc > best.auc ? d : best)).name,
  fullGainOverBestPair: {
    pair: bestPair.label,
    auc: full.auc - bestPair.auc,
    accuracy: full.accuracy - bestPair.accuracy,
  },
};
