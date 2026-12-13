import { Check, Square, X } from 'lucide-react';
import Spinner from '../ui/Spinner.jsx';
import { cx } from '../../utils/format.js';

/**
 * Real progress of a backend analysis.
 * `stages` is [{ id, label, status: pending|running|completed|failed }] and
 * `percent` / `message` come straight from the backend status endpoint.
 */
export default function AnalysisProgress({ stages, percent, message, cancelling = false, onCancel }) {
  const rounded = Math.max(0, Math.min(100, Math.round(percent)));

  return (
    <section className="card progress-card" aria-labelledby="progress-title">
      <header className="card__head">
        <h2 id="progress-title" className="card__title-lg">
          <Spinner size={18} />
          Analyzing video
        </h2>
        <button type="button" className="btn btn--ghost btn--sm" onClick={onCancel} disabled={cancelling}>
          <Square size={13} aria-hidden="true" />
          {cancelling ? 'Cancelling…' : 'Cancel'}
        </button>
      </header>

      <p className="progress-card__status" aria-live="polite">
        {message}
      </p>

      <div className="bar" role="progressbar" aria-label="Analysis progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={rounded}>
        <div className="bar__fill" style={{ width: `${rounded}%` }} />
      </div>

      <ol className="stage-list">
        {stages.map((stage) => {
          const state = stage.status === 'completed' ? 'done' : stage.status === 'running' ? 'active' : stage.status === 'failed' ? 'failed' : 'pending';
          return (
            <li key={stage.id} className={cx('stage', `stage--${state}`)}>
              <span className="stage__icon" aria-hidden="true">
                {state === 'done' ? <Check size={14} /> : state === 'active' ? <Spinner size={14} /> : state === 'failed' ? <X size={14} /> : null}
              </span>
              <span>{stage.label}</span>
              {stage.detail && <span className="stage__detail">{stage.detail}</span>}
              <span className="sr-only">
                {state === 'done' ? ' (done)' : state === 'active' ? ' (in progress)' : state === 'failed' ? ' (failed)' : ' (waiting)'}
              </span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
