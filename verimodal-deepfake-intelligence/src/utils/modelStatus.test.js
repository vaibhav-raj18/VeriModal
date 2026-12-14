// Run with: npm test   (Node's built-in test runner; no extra dependencies)
import test from 'node:test';
import assert from 'node:assert/strict';
import { describeInference, describeModel, describeVisualModel, settingRows } from './modelStatus.js';

const ready = { available: true, mode: 'checkpoint', state: 'ready', validation: 'unvalidated' };

test('no model information is reported as unknown, never as available', () => {
  for (const input of [null, undefined, {}, 'x', { available: undefined }]) {
    const info = describeModel(input);
    assert.equal(info.kind, 'unknown');
    assert.equal(info.genuine, false);
    assert.equal(info.scoresAvailable, false);
  }
});

test('a loaded checkpoint without an evaluation is genuine but explicitly not validated', () => {
  const info = describeModel({ ...ready, validation_reason: 'No held-out evaluation report found' });
  assert.equal(info.kind, 'unvalidated');
  assert.equal(info.genuine, true);
  assert.equal(info.tone, 'warning');
  assert.match(info.title, /not validated/i);
  assert.match(info.reason, /No held-out evaluation/);
  assert.equal(info.action, '', 'the backend reason already says what to do; do not repeat it');
  assert.match(describeModel(ready).action, /evaluate_model\.py/, 'without a backend reason the hint is shown');
});

test('"validated" requires the backend to say so', () => {
  assert.equal(describeModel({ ...ready, validation: 'validated' }).kind, 'validated');
  for (const validation of ['unvalidated', 'insufficient', undefined, 'VALIDATED']) {
    assert.notEqual(describeModel({ ...ready, validation }).kind, 'validated', String(validation));
  }
});

test('every unavailable state gives a specific title, an action, and no genuine scores', () => {
  const states = ['checkpoint_missing', 'missing_dependencies', 'checkpoint_unreadable',
    'checkpoint_invalid', 'checkpoint_incompatible', 'load_failed'];
  const titles = new Set();
  for (const state of states) {
    const info = describeModel({ available: false, state, unavailable_reason: `because ${state}` });
    assert.equal(info.kind, 'unavailable', state);
    assert.equal(info.genuine, false, state);
    assert.equal(info.scoresAvailable, false, state);
    assert.ok(info.action.length > 10, state);
    assert.equal(info.reason, `because ${state}`);
    titles.add(info.title);
  }
  assert.equal(titles.size, states.length, 'each state has its own title');
});

test('an unavailable model with an unrecognised state still reads as unavailable', () => {
  const info = describeModel({ available: false, state: 'something_new' });
  assert.equal(info.kind, 'unavailable');
  assert.equal(info.title, 'Visual model unavailable');
});

test('the test stub is flagged as danger and never genuine', () => {
  for (const model of [{ available: true, mode: 'test-stub' }, { available: true, state: 'test_stub' }]) {
    const info = describeModel(model);
    assert.equal(info.kind, 'stub');
    assert.equal(info.tone, 'danger');
    assert.equal(info.genuine, false);
    assert.match(info.summary, /NOT results/);
  }
});

test('a model that is still loading is not treated as ready or as failed', () => {
  const info = describeModel({ available: true, state: 'loading' });
  assert.equal(info.kind, 'loading');
  assert.equal(info.genuine, false);
});

test('status chip wording is stable', () => {
  assert.deepEqual(describeVisualModel(null), { tone: 'neutral', text: 'Unknown' });
  assert.deepEqual(describeVisualModel({ visual_model: { available: false, state: 'checkpoint_missing' } }),
    { tone: 'warning', text: 'Visual model unavailable' });
  assert.deepEqual(describeVisualModel({ visual_model: { available: true, mode: 'test-stub' } }),
    { tone: 'danger', text: 'Test stub active (not a real model)' });
  assert.deepEqual(describeVisualModel({ visual_model: { ...ready, validation: 'validated' } }),
    { tone: 'ok', text: 'Visual model loaded, validated' });
  assert.deepEqual(describeVisualModel({ visual_model: ready }),
    { tone: 'warning', text: 'Visual model loaded, not validated' });
});

test('a finished analysis is classified from its own evidence', () => {
  const scored = { visual: { status: 'completed', faces_used_for_verdict: 3, model: { mode: 'checkpoint', settings: { engine: 'onnxruntime' } } } };
  const genuine = describeInference(scored);
  assert.equal(genuine.kind, 'genuine');
  assert.match(genuine.text, /3 faces scored with the onnxruntime engine/);
  assert.match(genuine.text, /not proof/);

  assert.equal(describeInference({ visual: { status: 'completed', faces_used_for_verdict: 1, model: { mode: 'checkpoint' } } }).text.startsWith('1 face scored'), true);

  for (const visual of [
    { status: 'no_faces' }, { status: 'model_unavailable' }, { status: 'no_usable_faces' },
    { status: 'completed', faces_used_for_verdict: 0 }, { status: 'error' }, {},
  ]) {
    const info = describeInference({ visual });
    assert.equal(info.kind, 'no_inference', JSON.stringify(visual));
    assert.equal(info.title, 'No deepfake score was computed');
    assert.match(info.text, /not evidence that the video is genuine/);
  }
  assert.equal(describeInference(null).kind, 'no_inference');
});

test('a test stub result is never presented as a real analysis', () => {
  const info = describeInference({ visual: { status: 'completed', faces_used_for_verdict: 2, model: { mode: 'test-stub' } } });
  assert.equal(info.kind, 'stub');
  assert.equal(info.tone, 'danger');
});

test('settings rows flag unverified defaults and hide bookkeeping entries', () => {
  const rows = settingRows({
    input_size: 224, mean: [0.485, 0.456, 0.406], fake_class_index: 1, engine: 'onnxruntime',
    engine_note: 'long note', sources: { input_size: 'default (unverified)', mean: 'checkpoint', fake_class_index: 'default (unverified)' },
  });
  assert.deepEqual(rows.map((r) => r.key), ['input_size', 'mean', 'fake_class_index', 'engine']);
  assert.equal(rows.find((r) => r.key === 'input_size').unverified, true);
  assert.equal(rows.find((r) => r.key === 'mean').unverified, false);
  assert.equal(rows.find((r) => r.key === 'mean').value, '0.485, 0.456, 0.406');
  assert.equal(rows.find((r) => r.key === 'engine').unverified, false);
  assert.deepEqual(settingRows(null), []);
});
