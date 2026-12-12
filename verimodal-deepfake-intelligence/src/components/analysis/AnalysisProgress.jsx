import { Check, Square } from 'lucide-react';
import Spinner from '../ui/Spinner.jsx';
import { cx } from '../../utils/format.js';

export default function AnalysisProgress({ stages, completed, onCancel }) {
  const total = stages.length;
  const percent = Math.round((completed / total) * 100);
  const current = stages[Math.min(completed, total - 1)];

  return (
    <section className="card progress-card" aria-labelledby="progress-title">
      <header className="card__head">
        <h2 id="progress-title" className="card__title-lg">
          <Spinner size={18} />
          Running demo analysis
        </h2>
        <button type="button" className="btn btn--ghost btn--sm" onClick={onCancel}>
          <Square size={13} aria-hidden="true" />
          Cancel
        </button>
      </header>

      <p className="progress-card__status" aria-live="polite">
        {completed < total ? `${current}…` : 'Preparing the report…'}
      </p>

      <div className="bar" role="progressbar" aria-label="Analysis progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent}>
        <div className="bar__fill" style={{ width: `${percent}%` }} />
      </div>

      <ol className="stage-list">
        {stages.map((label, i) => {
          const state = i < completed ? 'done' : i === completed ? 'active' : 'pending';
          return (
            <li key={label} className={cx('stage', `stage--${state}`)}>
              <span className="stage__icon" aria-hidden="true">
                {state === 'done' ? <Check size={14} /> : state === 'active' ? <Spinner size={14} /> : null}
              </span>
              <span>{label}</span>
              <span className="sr-only">{state === 'done' ? ' (done)' : state === 'active' ? ' (in progress)' : ' (waiting)'}</span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
