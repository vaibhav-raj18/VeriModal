import Alert from './Alert.jsx';
import { describeModel } from '../../utils/modelStatus.js';

const ALERT_TONE = { warning: 'warning', danger: 'danger', info: 'info' };

/**
 * Says plainly whether genuine model inference is possible right now.
 * Shown for every state except "validated" and "unknown", so a visitor never
 * has to guess whether a score would come from the real checkpoint.
 */
export default function ModelStatusBanner({ model, className }) {
  const info = describeModel(model);
  if (info.kind === 'validated' || info.kind === 'unknown') return null;

  // "Loaded but not validated" is the expected state until an evaluation is run: informational, not an alarm.
  const tone = info.kind === 'unvalidated' ? 'info' : ALERT_TONE[info.tone] ?? 'info';
  return (
    <Alert tone={tone} title={info.title} className={className}>
      <p>{info.summary}</p>
      {info.reason && <p className="actual-muted">{info.reason}</p>}
      {info.action && <p>{info.action}</p>}
    </Alert>
  );
}
