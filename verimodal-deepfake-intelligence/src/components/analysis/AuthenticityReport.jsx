import { Download } from 'lucide-react';
import ScoreRing from '../ui/ScoreRing.jsx';
import Meter from '../ui/Meter.jsx';
import Alert from '../ui/Alert.jsx';
import { VerdictBadge } from '../ui/Badge.jsx';
import SegmentList from './SegmentList.jsx';
import { MODALITIES, MODALITY_ORDER } from '../../data/modalities.js';

export default function AuthenticityReport({ report, activeSegmentId, onShowOnTimeline, onExport }) {
  const authentic = report.verdict === 'AUTHENTIC';
  const generated = new Date(report.generatedAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

  return (
    <section className="report" aria-labelledby="report-title">
      <header className="report__head">
        <div>
          <h2 id="report-title">Authenticity report</h2>
          <p className="report__file">
            {report.input.name}, generated at {generated}
          </p>
        </div>
        <button type="button" className="btn btn--secondary btn--sm" onClick={onExport}>
          <Download size={15} aria-hidden="true" />
          Export JSON
        </button>
      </header>

      <Alert tone="warning" title="Illustrative sample report, not a model result">
        This is fixed, fictional demo data. No video was analysed and no model was run. Upload a video to get a real analysis from the
        VeriModal backend.
      </Alert>

      <div className="report__summary">
        <div className="card score-card">
          <h3 className="card__title">Overall authenticity</h3>
          <div className="score-card__body">
            <ScoreRing score={report.overallScore} tone={authentic ? 'ok' : 'bad'} />
            <div className="score-card__text">
              <VerdictBadge verdict={report.verdict} large />
              <p>
                {authentic
                  ? `Scores at or above ${report.decisionThreshold} are treated as authentic.`
                  : `Scores below ${report.decisionThreshold} are treated as manipulated.`}
              </p>
            </div>
          </div>
        </div>

        <div className="card modality-card">
          <h3 className="card__title">Modality breakdown</h3>
          <div className="modality-card__bars">
            {MODALITY_ORDER.map((key) => (
              <Meter key={key} label={MODALITIES[key].fullLabel} icon={MODALITIES[key].icon} value={report.breakdown[key]} />
            ))}
          </div>
        </div>
      </div>

      <SegmentList segments={report.segments} activeId={activeSegmentId} onShowOnTimeline={onShowOnTimeline} />
    </section>
  );
}
