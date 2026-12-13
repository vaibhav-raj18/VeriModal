import { Film } from 'lucide-react';
import Spinner from '../ui/Spinner.jsx';
import { AssessmentBadge, VerdictBadge, Badge } from '../ui/Badge.jsx';
import { formatBytes, formatTimestamp } from '../../utils/format.js';

function BackendReadout({ phase, result }) {
  if (phase === 'uploading' || phase === 'analyzing') {
    return (
      <div className="readout readout--running">
        <span className="readout__label">Assessment</span>
        <span className="readout__value">
          <Spinner size={16} /> {phase === 'uploading' ? 'Uploading' : 'Analyzing'}
        </span>
      </div>
    );
  }
  if (phase === 'done' && result) {
    const score = result.fusion?.headline_score?.value;
    return (
      <div className="readout">
        <span className="readout__label">Assessment</span>
        <AssessmentBadge verdict={result.fusion?.verdict} />
        {score !== null && score !== undefined && (
          <span className="readout__label">Visual model score (uncalibrated): {Number(score).toFixed(1)}%</span>
        )}
      </div>
    );
  }
  return (
    <div className="readout readout--idle">
      <span className="readout__label">Assessment</span>
      <span className="readout__value">{phase === 'failed' ? 'Analysis failed' : phase === 'cancelled' ? 'Cancelled' : 'Not analyzed yet'}</span>
    </div>
  );
}

function ScoreReadout({ phase, report }) {
  if (phase === 'running') {
    return (
      <div className="readout readout--running">
        <span className="readout__label">Authenticity score</span>
        <span className="readout__value">
          <Spinner size={16} /> Analyzing
        </span>
      </div>
    );
  }
  if (phase === 'done' && report) {
    return (
      <div className="readout">
        <span className="readout__label">Authenticity score</span>
        <span className="readout__value readout__value--score">
          {report.overallScore.toFixed(1)}
          <small>/ 100</small>
        </span>
        <VerdictBadge verdict={report.verdict} />
      </div>
    );
  }
  return (
    <div className="readout readout--idle">
      <span className="readout__label">Authenticity score</span>
      <span className="readout__value">Not analyzed yet</span>
    </div>
  );
}

export default function SelectedVideoCard({ info, phase, report, result, videoRef, onVideoMetadata, onVideoError }) {
  const rows = [
    ['File name', info.name],
    ['Source', info.source],
    ['Duration', Number.isFinite(info.duration) ? formatTimestamp(info.duration) : 'Reading…'],
    ['Resolution', info.resolution ?? (info.kind === 'upload' ? 'Reading…' : '–')],
    ['Frame rate', info.frameRate ?? '–'],
    ['Format', info.format ?? '–'],
    ['File size', formatBytes(info.sizeBytes)],
  ];

  return (
    <section className="card selected-video" aria-labelledby="selected-title">
      <header className="card__head">
        <h2 id="selected-title" className="card__title-lg">
          Selected video
        </h2>
        <Badge tone={info.kind === 'upload' ? 'info' : 'warning'}>{info.kind === 'upload' ? 'Local upload' : 'Illustrative sample'}</Badge>
      </header>

      <div className="video-stage">
        {info.previewUrl ? (
          <video
            key={info.previewUrl}
            ref={videoRef}
            className="video-stage__player"
            src={info.previewUrl}
            controls
            preload="metadata"
            onLoadedMetadata={onVideoMetadata}
            onError={onVideoError}
          />
        ) : (
          <div className="video-stage__placeholder">
            <Film size={30} aria-hidden="true" />
            <p className="video-stage__name">{info.name}</p>
            <p className="video-stage__hint">
              {info.kind === 'upload'
                ? 'This browser cannot preview the file, but the backend may still be able to analyse it.'
                : 'Sample entries are illustrative metadata only. No video file is bundled with this prototype.'}
            </p>
          </div>
        )}
      </div>

      <dl className="meta-grid">
        {rows.map(([label, value]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd title={typeof value === 'string' ? value : undefined}>{value}</dd>
          </div>
        ))}
      </dl>

      {info.kind === 'upload' ? <BackendReadout phase={phase} result={result} /> : <ScoreReadout phase={phase} report={report} />}
    </section>
  );
}
