import { ShieldAlert, ShieldCheck } from 'lucide-react';
import { cx } from '../../utils/format.js';

export function Badge({ tone = 'neutral', icon: Icon, children, className }) {
  return (
    <span className={cx('badge', `badge--${tone}`, className)}>
      {Icon && <Icon size={13} aria-hidden="true" />}
      {children}
    </span>
  );
}

/** AUTHENTIC / MANIPULATED status badge. */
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
