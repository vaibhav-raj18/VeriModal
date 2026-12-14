/**
 * Definitions only. This file deliberately holds NO performance numbers:
 * every figure shown in the interface comes from a held-out evaluation that
 * was actually run against the installed model (see /api/evaluation and
 * VeriModal-Backend/scripts/evaluate_model.py).
 */
export const METRICS = [
  {
    key: 'accuracy',
    label: 'Accuracy',
    name: 'Classification accuracy',
    definition: 'Share of evaluation items labelled correctly (real or fake) at the fixed 0.5 decision threshold.',
  },
  {
    key: 'precision',
    label: 'Precision',
    name: 'Positive predictive value',
    definition: 'Of the items the model called fake, the share that really were fake.',
  },
  {
    key: 'recall',
    label: 'Recall',
    name: 'True positive rate',
    definition: 'Of the items that really were fake, the share the model caught.',
  },
  {
    key: 'f1',
    label: 'F1-score',
    name: 'Harmonic mean of precision and recall',
    definition: 'A single number that is low when either precision or recall is low.',
  },
  {
    key: 'false_positive_rate',
    label: 'False positive rate',
    name: 'Genuine media flagged as fake',
    definition: 'Of the items that really were genuine, the share wrongly called fake.',
  },
  {
    key: 'false_negative_rate',
    label: 'False negative rate',
    name: 'Fake media missed',
    definition: 'Of the items that really were fake, the share wrongly called genuine.',
  },
  {
    key: 'roc_auc',
    label: 'ROC AUC',
    name: 'Area under the ROC curve',
    definition:
      'The chance that a randomly chosen fake scores higher than a randomly chosen real item, independent of any threshold. 1.0 is a perfect ranking, 0.5 is guessing, and values well below 0.5 suggest the class labels are inverted.',
  },
];
