import { cx } from '../../utils/format.js';
import { describeVisualModel, useBackend } from '../../context/BackendContext.jsx';

const DOT = { ok: 'ok', warning: 'warn', danger: 'bad', neutral: 'warn' };

/** Live backend status, taken from /api/health. Nothing here is assumed. */
export default function StatusIndicator({ compact = false }) {
  const { status, health } = useBackend();

  let tone = 'warn';
  let text = 'Checking backend…';
  let detail = '';

  if (status === 'online') {
    const model = describeVisualModel(health);
    tone = model.tone === 'ok' ? 'ok' : DOT[model.tone] ?? 'warn';
    text = 'Backend online';
    detail = model.text;
  } else if (status === 'offline') {
    tone = 'bad';
    text = 'Backend offline';
    detail = 'Start the Flask server';
  }

  return (
    <span
      className={cx('status-indicator', compact && 'status-indicator--compact')}
      role="status"
      title={detail ? `${text}: ${detail}` : text}
    >
      <span className={cx('status-dot', `status-dot--${tone}`)} aria-hidden="true" />
      <span className="status-indicator__text">
        {text}
        {!compact && detail && <span className="status-indicator__detail"> · {detail}</span>}
      </span>
    </span>
  );
}
