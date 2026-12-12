import { useMemo } from 'react';
import { MODALITIES, MODALITY_ORDER } from '../../data/modalities.js';
import { buildTraces } from '../../utils/analysis.js';
import { clamp, cx, formatClock, formatTimestamp } from '../../utils/format.js';

function Trace({ points }) {
  const count = points.length;
  return (
    <svg className="trace" viewBox={`0 0 ${count} 100`} preserveAspectRatio="none" aria-hidden="true" focusable="false">
      {points.map((point, i) => (
        <rect
          key={i}
          className={cx('trace__bar', point.flagged && 'trace__bar--flag')}
          x={i + 0.14}
          width={0.72}
          y={100 - point.value * 100}
          height={point.value * 100}
          style={{ '--i': i }}
        />
      ))}
    </svg>
  );
}

const CAPTIONS = {
  idle: 'Run the analysis to fill in the timeline.',
  running: 'Scanning the clip…',
  done: 'Illustrative traces: taller bars mean the signal looks consistent. Coral bars sit inside flagged segments.',
};

/**
 * Three tracks (visual, audio, lip-sync) across the clip, with flagged segments marked.
 * `status` is 'idle' | 'running' | 'done'. Pass `onSelect` to make the segment markers clickable.
 */
export default function ForensicTimeline({
  duration,
  segments = [],
  breakdown,
  seed = 'timeline',
  status = 'done',
  runMs = 3500,
  activeId = null,
  onSelect,
  compact = false,
  still = false,
  caption = true,
}) {
  const traces = useMemo(
    () => (status === 'done' && breakdown ? buildTraces({ duration, segments, breakdown, seed }) : null),
    [status, breakdown, duration, segments, seed],
  );

  const toPercent = (seconds) => (clamp(seconds, 0, duration) / duration) * 100;
  const ticks = [0, 0.25, 0.5, 0.75, 1];

  return (
    <div
      className={cx('timeline', compact && 'timeline--compact', still && 'timeline--still', `timeline--${status}`)}
      style={{ '--scan-ms': `${runMs}ms` }}
    >
      <div className="timeline__chart">
        <div className="timeline__labels" aria-hidden="true">
          <span className="timeline__label timeline__label--flags">Flagged</span>
          {MODALITY_ORDER.map((key) => {
            const { icon: Icon, label } = MODALITIES[key];
            return (
              <span className="timeline__label" key={key}>
                <Icon size={15} />
                {label}
              </span>
            );
          })}
          <span className="timeline__label timeline__label--axis" />
        </div>

        <div className="timeline__plot">
          {status === 'done' && (
            <div className="timeline__zones" aria-hidden="true">
              {segments.map((segment) => (
                <span
                  key={segment.id}
                  className={cx('timeline__zone', activeId === segment.id && 'is-active')}
                  style={{ left: `${toPercent(segment.start)}%`, width: `${((segment.end - segment.start) / duration) * 100}%` }}
                />
              ))}
            </div>
          )}

          <div className="timeline__row timeline__row--flags">
            {status === 'done' &&
              segments.map((segment, index) => {
                const style = { left: `${toPercent(segment.start)}%`, width: `${((segment.end - segment.start) / duration) * 100}%` };
                const text = `Segment ${index + 1}, ${formatTimestamp(segment.start)} to ${formatTimestamp(segment.end)}, ${segment.type}`;
                return onSelect ? (
                  <button
                    key={segment.id}
                    type="button"
                    className={cx('timeline__flag', activeId === segment.id && 'is-active')}
                    style={style}
                    onClick={() => onSelect(segment)}
                    aria-label={text}
                    aria-pressed={activeId === segment.id}
                    title={text}
                  >
                    {index + 1}
                  </button>
                ) : (
                  <span key={segment.id} className="timeline__flag" style={style} title={text}>
                    {index + 1}
                  </span>
                );
              })}
          </div>

          {MODALITY_ORDER.map((key) => (
            <div className="timeline__row timeline__row--track" key={key}>
              {traces ? <Trace points={traces[key]} /> : <span className="timeline__baseline" />}
            </div>
          ))}

          <div className="timeline__axis" aria-hidden="true">
            {ticks.map((fraction, i) => (
              <span
                key={fraction}
                className={cx('timeline__tick', i === 0 && 'is-first', i === ticks.length - 1 && 'is-last')}
                style={{ left: `${fraction * 100}%` }}
              >
                {formatClock(duration * fraction)}
              </span>
            ))}
          </div>

          {status === 'running' && <span className="timeline__scan" aria-hidden="true" />}
        </div>
      </div>
      {caption && <p className="timeline__caption">{CAPTIONS[status]}</p>}
    </div>
  );
}
