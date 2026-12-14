import PageHeader from '../components/ui/PageHeader.jsx';
import Alert from '../components/ui/Alert.jsx';
import { Badge } from '../components/ui/Badge.jsx';
import { useBackend } from '../context/BackendContext.jsx';
import { METRICS } from '../data/benchmarks.js';

const asPercent = (value) => (value === null || value === undefined ? '—' : `${(value * 100).toFixed(1)}%`);
const asAuc = (value) => (value === null || value === undefined ? '—' : value.toFixed(3));
const baseName = (path) => (path ? String(path).split(/[\\/]/).filter(Boolean).pop() : '—');

const FORMAT = {
  accuracy: asPercent,
  precision: asPercent,
  recall: asPercent,
  f1: asPercent,
  false_positive_rate: asPercent,
  false_negative_rate: asPercent,
  roc_auc: asAuc,
};

function MeasuredResults() {
  const { status, evaluation } = useBackend();
  const metrics = evaluation?.metrics;

  if (status === 'checking') {
    return (
      <section className="card" aria-labelledby="measured-title">
        <h2 id="measured-title" className="card__title-lg">
          Measured results
        </h2>
        <p className="card__lead">Checking the backend…</p>
      </section>
    );
  }

  if (status === 'offline') {
    return (
      <section className="card" aria-labelledby="measured-title">
        <h2 id="measured-title" className="card__title-lg">
          Measured results
        </h2>
        <Alert tone="warning" title="Backend not reachable">
          Measured results are stored with the backend, which cannot be reached right now, so nothing is shown rather than guessing.
        </Alert>
      </section>
    );
  }

  if (!metrics) {
    return (
      <section className="card" aria-labelledby="measured-title">
        <h2 id="measured-title" className="card__title-lg">
          Measured results
        </h2>
        <Alert tone="info" title="No held-out evaluation has been recorded">
          This installation has not been evaluated on labelled data, so VeriModal reports no accuracy, AUC or other performance figure.
          {evaluation?.reason ? ` ${evaluation.reason}` : ''}
        </Alert>
        <p className="card__lead">
          In the backend folder, run{' '}
          <code>python scripts/evaluate_model.py crops &lt;folder&gt; --dataset "&lt;name&gt;" --write-report</code> on a folder holding <code>real</code> and{' '}
          <code>fake</code> sub-folders (see docs/EVALUATION.md). Until a report exists, assessments are capped at “Suspicious” or “Inconclusive”.
        </p>
      </section>
    );
  }

  const matrix = metrics.confusion_matrix ?? {};
  return (
    <section className="card" aria-labelledby="measured-title">
      <header className="card__head">
        <h2 id="measured-title" className="card__title-lg">
          Measured results
        </h2>
        <Badge tone={evaluation.validated ? 'ok' : 'warning'}>{evaluation.validated ? 'Passes the validation gate' : 'Below the validation gate'}</Badge>
      </header>

      {!evaluation.validated && evaluation.reason && (
        <Alert tone="warning" title="Not enough to trust the model yet">
          {evaluation.reason}.
        </Alert>
      )}

      <dl className="kv-list">
        <div>
          <dt>Evaluated on</dt>
          <dd>
            {evaluation.n_samples} {evaluation.unit ?? 'items'} ({metrics.n_real} real, {metrics.n_fake} fake)
          </dd>
        </div>
        <div>
          <dt>Dataset folder</dt>
          <dd>{baseName(evaluation.dataset)}</dd>
        </div>
        <div>
          <dt>Evaluated at</dt>
          <dd>{evaluation.evaluated_at ?? '—'}</dd>
        </div>
        <div>
          <dt>Decision threshold</dt>
          <dd>{metrics.threshold} (fixed, not tuned)</dd>
        </div>
        {METRICS.map((metric) => (
          <div key={metric.key}>
            <dt>{metric.label}</dt>
            <dd>{FORMAT[metric.key](metrics[metric.key])}</dd>
          </div>
        ))}
      </dl>

      <div className="simple-table-wrap">
        <table className="simple-table">
          <caption className="sr-only">Confusion matrix</caption>
          <thead>
            <tr>
              <th scope="col">Actual \ Predicted</th>
              <th scope="col">Genuine</th>
              <th scope="col">Fake</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Genuine</th>
              <td>{matrix.tn ?? '—'}</td>
              <td>{matrix.fp ?? '—'}</td>
            </tr>
            <tr>
              <th scope="row">Fake</th>
              <td>{matrix.fn ?? '—'}</td>
              <td>{matrix.tp ?? '—'}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <p className="card__foot">
        These figures were measured on the dataset named above and describe the visual face classifier only. They say nothing about audio or
        audio-visual analysis, and they do not transfer automatically to other manipulation methods or recording conditions.
      </p>
    </section>
  );
}

function TargetCard() {
  return (
    <section className="card" aria-labelledby="target-title">
      <h2 id="target-title" className="card__title-lg">
        The 90% accuracy target
      </h2>
      <Alert tone="info" title="A goal, not a result">
        The project aims for at least 90% accuracy. That has not been demonstrated unless the measured results above say so.
      </Alert>
      <p className="card__lead">Establishing it honestly needs:</p>
      <ul className="note-list">
        <li>A labelled set of real and manipulated videos (or face crops) that the model was never trained or tuned on.</li>
        <li>At least 100 items, ideally balanced between real and fake, covering several manipulation methods and recording conditions.</li>
        <li>One fixed decision threshold chosen before looking at the test results, not adjusted afterwards to raise the score.</li>
        <li>A check that the class labels are not inverted (a ROC AUC far below 0.5 is a warning sign).</li>
      </ul>
      <p className="card__foot">
        Context: Katamneni and Rattani (2024), arXiv:2408.01532, is the research reference for this project. VeriModal does not reproduce that
        work and does not claim its results as its own.
      </p>
    </section>
  );
}

function MetricDefinitions() {
  return (
    <section className="card" aria-labelledby="metrics-title">
      <header className="card__head">
        <h2 id="metrics-title" className="card__title-lg">
          What the metrics mean
        </h2>
      </header>
      <dl className="definitions">
        {METRICS.map((metric) => (
          <div key={metric.key}>
            <dt>
              {metric.label}
              <span>{metric.name}</span>
            </dt>
            <dd>{metric.definition}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

export default function Benchmarks() {
  return (
    <>
      <PageHeader title="Model evaluation">
        What has actually been measured for the installed visual model, how to measure more, and what the numbers mean.
      </PageHeader>
      <div className="stack">
        <MeasuredResults />
        <TargetCard />
        <MetricDefinitions />
      </div>
    </>
  );
}
