import { useEffect, useState } from 'react';
import { cx, formatPercent, scoreTone } from '../../utils/format.js';

/** Labelled 0-100 progress bar. The fill grows from 0 on mount. */
export default function Meter({ label, value, icon: Icon, tone, caption }) {
  const [shown, setShown] = useState(0);
  useEffect(() => {
    const id = setTimeout(() => setShown(value), 60);
    return () => clearTimeout(id);
  }, [value]);

  const resolved = tone ?? scoreTone(value);
  return (
    <div className="meter">
      <div className="meter__head">
        <span className="meter__label">
          {Icon && <Icon size={16} aria-hidden="true" />}
          {label}
        </span>
        <span className={cx('meter__value', `tone-${resolved}`)}>{formatPercent(value)}</span>
      </div>
      <div
        className="meter__track"
        role="progressbar"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(value)}
      >
        <div className={cx('meter__fill', `meter__fill--${resolved}`)} style={{ width: `${shown}%` }} />
      </div>
      {caption && <p className="meter__caption">{caption}</p>}
    </div>
  );
}
