import { useState } from 'react';
import { CheckCircle2, Info, TriangleAlert, CircleAlert, X } from 'lucide-react';
import { cx } from '../../utils/format.js';

const ICONS = { info: Info, success: CheckCircle2, warning: TriangleAlert, danger: CircleAlert };

/** Inline alert. With `dismissible` it can be closed, and stays closed until the page remounts. */
export default function Alert({ tone = 'info', title, children, dismissible = false, className }) {
  const [open, setOpen] = useState(true);
  if (!open) return null;
  const Icon = ICONS[tone] ?? Info;
  return (
    <div className={cx('alert', `alert--${tone}`, className)} role={tone === 'danger' ? 'alert' : 'note'}>
      <Icon className="alert__icon" size={18} aria-hidden="true" />
      <div className="alert__body">
        {title && <p className="alert__title">{title}</p>}
        <div className="alert__text">{children}</div>
      </div>
      {dismissible && (
        <button type="button" className="icon-btn icon-btn--sm" onClick={() => setOpen(false)} aria-label="Dismiss alert">
          <X size={16} aria-hidden="true" />
        </button>
      )}
    </div>
  );
}
