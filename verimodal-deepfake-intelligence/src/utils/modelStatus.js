/**
 * Pure helpers that turn what the backend reports about the visual model into
 * wording and tones for the UI. Nothing here invents a status: every output is
 * derived from the `visual_model` object of /api/health (or the `visual.model`
 * object of a finished analysis), and an unknown state is shown as unknown.
 *
 * Kept free of React so it can be unit-tested with `npm test` (node --test).
 */

/** Copy for each way the model can be unavailable. `state` codes come from the backend. */
const UNAVAILABLE = {
  checkpoint_missing: {
    title: 'Model checkpoint not found',
    action: 'Rebuild it with python scripts\\reconstruct_checkpoint.py (see docs/MODEL_SETUP.md).',
  },
  missing_dependencies: {
    title: 'Inference runtime not installed',
    action: 'Run setup_windows.bat, or install onnxruntime (or torch and timm) in the backend environment.',
  },
  checkpoint_unreadable: {
    title: 'Model checkpoint could not be read',
    action: 'Re-run python scripts\\reconstruct_checkpoint.py; it verifies every archive volume.',
  },
  checkpoint_invalid: {
    title: 'Model checkpoint is not valid',
    action: 'Run python scripts\\inspect_checkpoint.py to see what is wrong with the file.',
  },
  checkpoint_incompatible: {
    title: 'Model checkpoint does not fit the Xception architecture',
    action: 'Run python scripts\\inspect_checkpoint.py for the exact mismatch.',
  },
  load_failed: {
    title: 'Model failed to load',
    action: 'See the reason below and docs/TROUBLESHOOTING.md.',
  },
};

/**
 * Describe the visual model.
 * @param {object|null|undefined} model  `health.visual_model` or `result.visual.model`
 * @returns {{
 *   kind: 'unknown'|'unavailable'|'loading'|'stub'|'unvalidated'|'validated',
 *   tone: 'neutral'|'info'|'warning'|'danger'|'ok',
 *   genuine: boolean,          // true only when a real checkpoint can/did produce the scores
 *   scoresAvailable: boolean,
 *   title: string, summary: string, action: string, reason: string|null,
 * }}
 */
export function describeModel(model) {
  if (!model || typeof model !== 'object') {
    return {
      kind: 'unknown', tone: 'neutral', genuine: false, scoresAvailable: false,
      title: 'Model status unknown', summary: 'The backend did not report the state of the visual model.',
      action: '', reason: null,
    };
  }

  const reason = model.load_error ?? model.unavailable_reason ?? null;

  if (model.mode === 'test-stub' || model.state === 'test_stub') {
    return {
      kind: 'stub', tone: 'danger', genuine: false, scoresAvailable: true,
      title: 'Test stub active (not a real model)',
      summary: 'Scores come from a stand-in used by automated tests. They are NOT results from the trained Xception checkpoint.',
      action: 'Restart the backend without VERIMODAL_ENABLE_TEST_HOOKS.', reason,
    };
  }

  if (model.state === 'loading') {
    return {
      kind: 'loading', tone: 'info', genuine: false, scoresAvailable: false,
      title: 'Model is loading',
      summary: 'The Xception checkpoint is being loaded. The first analysis may wait for it.',
      action: '', reason: null,
    };
  }

  if (model.available === false || (model.state && UNAVAILABLE[model.state])) {
    const copy = UNAVAILABLE[model.state] ?? {
      title: 'Visual model unavailable',
      action: 'See docs/MODEL_SETUP.md.',
    };
    return {
      kind: 'unavailable', tone: 'warning', genuine: false, scoresAvailable: false,
      title: copy.title,
      summary: 'No deepfake score will be computed. Uploaded videos still get face detection and audio checks, and an honest "inconclusive" assessment.',
      action: copy.action, reason,
    };
  }

  if (model.available !== true) {
    return {
      kind: 'unknown', tone: 'neutral', genuine: false, scoresAvailable: false,
      title: 'Model status unknown', summary: 'The backend did not say whether the visual model is available.',
      action: '', reason: null,
    };
  }

  if (model.validation === 'validated') {
    return {
      kind: 'validated', tone: 'ok', genuine: true, scoresAvailable: true,
      title: 'Visual model loaded, validated',
      summary: 'A held-out evaluation of this exact checkpoint and these settings is on record. See Model Evaluation for the measured numbers.',
      action: '', reason: null,
    };
  }

  return {
    kind: 'unvalidated', tone: 'warning', genuine: true, scoresAvailable: true,
    title: 'Visual model loaded, not validated',
    summary: 'Scores come from the real checkpoint, but no held-out evaluation of it is on record, so verdicts are deliberately limited and scores are uncalibrated.',
    // The backend's own reason already says how to produce an evaluation; only add our hint when it did not.
    action: model.validation_reason ? '' : 'Run scripts\\evaluate_model.py on a labelled test set to produce an evaluation.',
    reason: model.validation_reason ?? reason,
  };
}

/** Short text + tone for the status chip. Wording is stable: the browser tests look for it. */
export function describeVisualModel(health) {
  const info = describeModel(health?.visual_model);
  if (info.kind === 'unknown') return { tone: 'neutral', text: 'Unknown' };
  if (info.kind === 'unavailable') return { tone: 'warning', text: 'Visual model unavailable' };
  if (info.kind === 'loading') return { tone: 'neutral', text: 'Visual model loading' };
  return { tone: info.tone, text: info.title };
}

/**
 * What kind of evidence does a FINISHED analysis hold?
 *  - 'genuine'      scores were computed by the real checkpoint
 *  - 'stub'         scores came from a test stand-in (must never be read as results)
 *  - 'no_inference' no deepfake score was computed at all
 */
export function describeInference(result) {
  const visual = result?.visual ?? {};
  const model = visual.model ?? {};
  const scored = visual.status === 'completed' && (visual.faces_used_for_verdict ?? 0) > 0;

  if (model.mode === 'test-stub') {
    return {
      kind: 'stub', tone: 'danger',
      title: 'Test stub: not a real analysis',
      text: 'These scores were NOT produced by the trained Xception model. Do not interpret them.',
    };
  }
  if (!scored) {
    const why = {
      no_faces: 'no face was detected',
      model_unavailable: 'the visual model is unavailable',
      no_usable_faces: 'the faces were too small, blurry or partial to score',
    }[visual.status];
    return {
      kind: 'no_inference', tone: 'warning',
      title: 'No deepfake score was computed',
      text: `${why ? `Because ${why}, ` : ''}no visual score exists for this video. This is not evidence that the video is genuine.`,
    };
  }
  const engine = model.settings?.engine;
  return {
    kind: 'genuine', tone: 'info',
    title: 'Scored by the Xception checkpoint',
    text: `${visual.faces_used_for_verdict} face${visual.faces_used_for_verdict === 1 ? '' : 's'} scored${engine ? ` with the ${engine} engine` : ''}. Scores are uncalibrated model outputs, not proof either way.`,
  };
}

const SETTING_LABELS = {
  input_size: 'Input size (px)',
  mean: 'Normalisation mean',
  std: 'Normalisation std',
  fake_class_index: 'Fake class index',
  engine: 'Inference engine',
  weights_key: 'Weights stored under',
};

/**
 * Rows for the settings table: readable labels, with each value marked
 * "unverified default" when the checkpoint did not store it.
 * `sources` and `engine_note` are handled separately and not listed as values.
 */
export function settingRows(settings) {
  if (!settings || typeof settings !== 'object') return [];
  const sources = settings.sources && typeof settings.sources === 'object' ? settings.sources : {};
  return Object.entries(settings)
    .filter(([key]) => key !== 'sources' && key !== 'engine_note')
    .map(([key, value]) => {
      const source = sources[key];
      return {
        key,
        label: SETTING_LABELS[key] ?? key.replace(/_/g, ' '),
        value: Array.isArray(value) ? value.join(', ') : String(value),
        unverified: typeof source === 'string' && source.startsWith('default'),
        source: source ?? null,
      };
    });
}
