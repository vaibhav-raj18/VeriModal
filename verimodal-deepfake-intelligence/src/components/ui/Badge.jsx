import { CircleHelp, ShieldAlert, ShieldCheck, TriangleAlert } from 'lucide-react';
import { cx } from '../../utils/format.js';

export function Badge({ tone = 'neutral', icon: Icon, children, className }) {
  return (
    <span className={cx('badge', `badge--${tone}`, className)}>
      {Icon && <Icon size={13} aria-hidden="true" />}
      {children}
    </span>
  );
}

/** AUTHENTIC / MANIPULATED status badge (used by the illustrative sample reports). */
export function VerdictBadge({ verdict, large = false }) {
  const authentic = verdict === 'AUTHENTIC';
  const Icon = authentic ? ShieldCheck : ShieldAlert;
  return (
    <span className={cx('verdict', authentic ? 'verdict--ok' : 'verdict--bad', large && 'verdict--lg')}>
      <Icon size={large ? 20 : 15} aria-hidden="true" />
      {verdict}
    </span>
  );
}

/**
 * Wording and tone for the backend's fusion verdicts. These are deliberately
 * hedged: even "Likely genuine" is an assessment, not proof.
 */
export const ASSESSMENTS = {
  LIKELY_MANIPULATED: { label: 'Likely manipulated', tone: 'bad', icon: ShieldAlert },
  SUSPICIOUS: { label: 'Suspicious', tone: 'warn', icon: TriangleAlert },
  INCONCLUSIVE: { label: 'Inconclusive', tone: 'neutral', icon: CircleHelp },
  LIKELY_GENUINE: { label: 'Likely genuine', tone: 'ok', icon: ShieldCheck },
};

export function AssessmentBadge({ verdict, large = false }) {
  const entry = ASSESSMENTS[verdict] ?? ASSESSMENTS.INCONCLUSIVE;
  const Icon = entry.icon;
  return (
    <span className={cx('verdict', `verdict--${entry.tone}`, large && 'verdict--lg')}>
      <Icon size={large ? 20 : 15} aria-hidden="true" />
      {entry.label}
    </span>
  );
}
