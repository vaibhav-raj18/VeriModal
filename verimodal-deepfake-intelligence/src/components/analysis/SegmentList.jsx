import { ShieldCheck } from 'lucide-react';
import { RegionMap, BandMap } from './RegionMaps.jsx';
import Meter from '../ui/Meter.jsx';
import { Badge } from '../ui/Badge.jsx';
import { MODALITIES } from '../../data/modalities.js';
import { cx, formatTimestamp } from '../../utils/format.js';

function SegmentCard({ segment, index, active, onShowOnTimeline }) {
  const length = segment.end - segment.start;
  return (
    <li id={`segment-${segment.id}`} className={cx('segment', active && 'is-active')}>
      <header className="segment__head">
        <div>
          <h4>
            Segment {index + 1}: {segment.type}
          </h4>
          <p className="segment__time">
            {formatTimestamp(segment.start)} to {formatTimestamp(segment.end)} ({length.toFixed(1)} s)
          </p>
        </div>
        <button type="button" className="btn btn--ghost btn--sm" onClick={() => onShowOnTimeline(segment)}>
          Show on timeline
        </button>
      </header>

      <div className="segment__body">
        <dl className="facts">
          <div>
            <dt>Start</dt>
            <dd>{formatTimestamp(segment.start)}</dd>
          </div>
          <div>
            <dt>End</dt>
            <dd>{formatTimestamp(segment.end)}</dd>
          </div>
          <div className="facts__wide">
            <dt>Suspected manipulation</dt>
            <dd>{segment.type}</dd>
          </div>
          <div className="facts__wide">
            <dt>Spatial region</dt>
            <dd>{segment.spatial.label}</dd>
          </div>
          <div className="facts__wide">
            <dt>Audio frequency region</dt>
            <dd>{segment.frequency ? `${segment.frequency.low}–${segment.frequency.high} kHz` : 'Not applicable (visual only)'}</dd>
          </div>
          <div className="facts__wide">
            <dt>Flagged by</dt>
            <dd className="chip-row">
              {segment.flagged.map((key) => (
                <Badge key={key} tone="neutral">
                  {MODALITIES[key].label}
                </Badge>
              ))}
            </dd>
          </div>
        </dl>

        <div className="segment__viz">
          <Meter label="Confidence" value={segment.confidence} tone="bad" />
          <div className="segment__maps">
            <div>
              <p className="viz-title">Frame region</p>
              <RegionMap region={segment.spatial} />
            </div>
            <div>
              <p className="viz-title">Audio band</p>
              <BandMap band={segment.frequency} />
            </div>
          </div>
        </div>
      </div>

      <p className="segment__note">{segment.note}</p>
    </li>
  );
}

export default function SegmentList({ segments, activeId, onShowOnTimeline }) {
  const count = segments.length;
  return (
    <section className="card segments" aria-labelledby="segments-title">
      <header className="card__head">
        <h3 id="segments-title">Suspicious segments</h3>
        <Badge tone={count === 0 ? 'ok' : 'bad'}>{count === 0 ? 'None found' : `${count} detected`}</Badge>
      </header>

      {count === 0 ? (
        <div className="empty-state empty-state--ok">
          <ShieldCheck size={30} aria-hidden="true" />
          <h4>No suspicious segments</h4>
          <p>Visual, audio and lip-sync signals stayed consistent from the first frame to the last, so nothing was flagged.</p>
        </div>
      ) : (
        <ol className="segment-list">
          {segments.map((segment, index) => (
            <SegmentCard
              key={segment.id}
              segment={segment}
              index={index}
              active={activeId === segment.id}
              onShowOnTimeline={onShowOnTimeline}
            />
          ))}
        </ol>
      )}
    </section>
  );
}
