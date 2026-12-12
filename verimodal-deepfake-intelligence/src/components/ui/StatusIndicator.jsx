import { cx } from '../../utils/format.js';

/** Overall system status. Demo mode: the interface is up, but no inference backend is attached. */
export default function StatusIndicator({ compact = false }) {
  return (
    <span className={cx('status-indicator', compact && 'status-indicator--compact')} role="status">
      <span className="status-dot status-dot--ok" aria-hidden="true" />
      <span className="status-indicator__text">
        System operational<span className="status-indicator__detail"></span>
      </span>
    </span>
  );
}
