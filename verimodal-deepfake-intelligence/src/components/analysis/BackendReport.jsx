import { useState } from 'react';
import { Download, ImageOff, Info, Trash2 } from 'lucide-react';
import Alert from '../ui/Alert.jsx';
import { AssessmentBadge, ASSESSMENTS, Badge } from '../ui/Badge.jsx';
import { evidenceCropUrl, evidenceFrameUrl } from '../../services/api.js';
import { describeInference, settingRows } from '../../utils/modelStatus.js';
import '../../styles/actual-dashboard.css';

/* ---------- helpers ---------- */

const dash = '—';
const num = (value, digits = 2) =>
  value === null || value === undefined || Number.isNaN(Number(value)) ? dash : Number(Number(value).toFixed(digits));
const pct = (value, digits = 1) => (value === null || value === undefined ? dash : `${num(value, digits)}%`);
const text = (value) =>
  value === null || value === undefined || value === '' ? dash : typeof value === 'object' ? JSON.stringify(value) : String(value);
const bytes = (value) => {
  if (!Number.isFinite(value)) return dash;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(0)} KB`;
  return `${(value / (1024 * 1024)).toFixed(1)} MB`;
};
const seconds = (value) => (value === null || value === undefined ? dash : `${num(value, 2)} s`);
const sentence = (value) => (value ? value.charAt(0).toUpperCase() + value.slice(1) : dash);
const statusClass = (status) => String(status || 'NOT_ANALYZED').toLowerCase().replace(/_/g, '-');
const statusText = (status) => String(status || 'NOT_ANALYZED').replace(/_/g, ' ');

function Row({ label, value }) {
  return (
    <div>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function Heading({ eyebrow, title, children }) {
  return (
    <div className="actual-section-heading">
      <div>
        <span className="result-card__eyebrow">{eyebrow}</span>
        <h3>{title}</h3>
        {children}
      </div>
    </div>
  );
}

/** Evidence image from the backend; shows a placeholder if it is missing. */
function EvidenceImage({ src, alt, className }) {
  const [failed, setFailed] = useState(false);
  if (!src || failed) {
    return (
      <span className={`frame-card__noimg ${className ?? ''}`}>
        <ImageOff size={18} aria-hidden="true" />
        <span>No annotated image</span>
      </span>
    );
  }
  return <img className={className} src={src} alt={alt} loading="lazy" onError={() => setFailed(true)} />;
}

const MODALITY_TITLES = { visual: 'Visual (face classifier)', audio: 'Audio', audio_visual: 'Audio-visual consistency' };

function modalitySummary(key, result) {
  const { visual, audio, audio_visual: av } = result;
  if (key === 'visual') {
    const labels = {
      completed: 'Faces were scored by the Xception model.',
      no_faces: 'No face detected, so visual analysis was unavailable.',
      model_unavailable: 'Faces found, but the visual model is unavailable.',
      no_usable_faces: 'Faces were too small, blurry or partial to score.',
      error: 'Visual analysis failed.',
    };
    return labels[visual?.status] ?? 'Not available.';
  }
  if (key === 'audio') {
    if (audio?.status === 'no_audio_track') return 'No audio track. Nothing to analyse.';
    if (audio?.status === 'completed') {
      return audio.deepfake_detector?.available
        ? 'Audio signal quality and a trained detector result are available.'
        : 'Signal quality checked only. Audio authenticity was NOT assessed (no trained detector).';
    }
    return audio?.reason ?? 'Audio analysis unavailable.';
  }
  if (av?.status === 'completed') return `${sentence(String(av.result).replace(/_/g, ' '))}. Preliminary and informational only.`;
  return av?.reason ? `Not assessed: ${av.reason}` : 'Not assessed.';
}

/* ---------- main component ---------- */

export default function BackendReport({ result, onExport, onDelete, deleting = false }) {
  const [tab, setTab] = useState('overview');
  const [flaggedOnly, setFlaggedOnly] = useState(false);
  const [selectedFrame, setSelectedFrame] = useState(null);
  const [showAll, setShowAll] = useState(false);

  const { fusion = {}, visual = {}, audio = {}, media = {}, errors = [] } = result;
  const av = result.audio_visual ?? {};
  const videoId = result.video_id;
  const localization = visual.frame_localization;
  const frames = localization?.frames ?? [];
  const visibleFrames = flaggedOnly ? frames.filter((frame) => frame.status === 'FLAGGED') : frames;
  const predictions = visual.predictions ?? [];
  const shownPredictions = showAll ? predictions : predictions.slice(0, 5);
  const timestamps = visual.timestamps ?? {};
  const quality = audio.quality;
  const metrics = quality?.quality_metrics;
  const features = audio.features?.features ?? audio.features;
  const hasFeatures = features && Array.isArray(features.mfcc_mean);
  const detector = audio.deepfake_detector ?? {};
  const model = visual.model ?? {};
  const validation = model.validation ?? fusion.model_validation ?? {};
  const assessment = ASSESSMENTS[fusion.verdict] ?? ASSESSMENTS.INCONCLUSIVE;
  const headline = fusion.headline_score;
  const inference = describeInference(result);
  const timestampOf = (frame) => {
    const value = timestamps[frame.frame];
    return value === undefined ? dash : `${num(value, 2)} s`;
  };

  const tabs = [
    ['overview', 'Overview'],
    ['frames', 'Frames', localization ? localization.frames_flagged : null],
    ['audio', 'Audio & sync'],
    ['technical', 'Technical'],
  ];

  return (
    <section className="report actual-dashboard" aria-labelledby="report-title">
      <header className="report__head actual-dashboard__header">
        <div>
          <span className="result-card__eyebrow">VERIMODAL FORENSIC REPORT</span>
          <h2 id="report-title">Analysis Results</h2>
          <p className="report__file">{result.original_filename ?? 'Uploaded video'}</p>
        </div>
        <div className="report__actions">
          <Badge tone="ok">Analysis complete</Badge>
          <button type="button" className="btn btn--secondary btn--sm" onClick={onExport}>
            <Download size={15} aria-hidden="true" />
            Export JSON
          </button>
          <button type="button" className="btn btn--ghost btn--sm" onClick={onDelete} disabled={deleting}>
            <Trash2 size={15} aria-hidden="true" />
            {deleting ? 'Deleting…' : 'Delete uploaded data'}
          </button>
        </div>
      </header>

      <Alert tone={inference.kind === 'stub' ? 'danger' : inference.kind === 'no_inference' ? 'warning' : 'info'} title={inference.title}>
        {inference.text}
      </Alert>

      <nav className="actual-dashboard__tabs" aria-label="Analysis result sections">
        {tabs.map(([id, label, count]) => (
          <button key={id} type="button" className={tab === id ? 'active' : ''} onClick={() => setTab(id)}>
            {label}
            {count !== null && count !== undefined && <span>{count}</span>}
          </button>
        ))}
      </nav>

      {/* ============ OVERVIEW ============ */}
      {tab === 'overview' && (
        <div className="actual-dashboard__content">
          <article className={`assess-banner assess-banner--${assessment.tone}`}>
            <div className="assess-banner__top">
              <div className="assess-banner__headline">
                <AssessmentBadge verdict={fusion.verdict} large />
                <Badge tone="info">Evidence strength: {sentence(fusion.evidence_strength)}</Badge>
              </div>
              {headline && headline.value !== null && headline.value !== undefined ? (
                <div className="assess-banner__score">
                  <strong>{pct(headline.value, 1)}</strong>
                  <span>Visual model score (uncalibrated). Not the probability that the video is fake.</span>
                </div>
              ) : (
                <div className="assess-banner__score">
                  <strong>No score</strong>
                  <span>No deepfake score was computed: there was no usable visual evidence. This is not evidence that the video is genuine.</span>
                </div>
              )}
            </div>

            {fusion.capped_by_validation && (
              <p className="actual-disclaimer">
                <strong>Capped:</strong> the rules alone would have said “{ASSESSMENTS[fusion.verdict_before_validation_cap]?.label ?? fusion.verdict_before_validation_cap}”, but the
                visual model has not passed a held-out evaluation yet ({validation.reason ?? 'no evaluation on record'}), so the assessment is
                limited.
              </p>
            )}

            {fusion.reasons?.length > 0 && (
              <div>
                <p className="note-list__title">Why this assessment</p>
                <ul className="note-list">
                  {fusion.reasons.map((reason, index) => (
                    <li key={index}>{reason}</li>
                  ))}
                </ul>
              </div>
            )}
            {fusion.caveats?.length > 0 && (
              <div>
                <p className="note-list__title">Caveats</p>
                <ul className="note-list note-list--caveats">
                  {fusion.caveats.map((caveat, index) => (
                    <li key={index}>{caveat}</li>
                  ))}
                </ul>
              </div>
            )}
          </article>

          <div className="modality-status-grid">
            {Object.keys(MODALITY_TITLES).map((key) => (
              <div className="modality-status" key={key}>
                <h4>{MODALITY_TITLES[key]}</h4>
                <Badge tone={fusion.modalities?.[key]?.used_in_verdict ? 'ok' : 'neutral'}>
                  {fusion.modalities?.[key]?.used_in_verdict ? 'Used in assessment' : 'Not used in assessment'}
                </Badge>
                <p>{modalitySummary(key, result)}</p>
              </div>
            ))}
          </div>

          <div className="actual-overview-grid">
            <article className="card actual-stats-card">
              <Heading eyebrow="DETECTION SUMMARY" title="Processing Statistics" />
              <div className="actual-stat-grid">
                <div className="actual-stat">
                  <strong>{text(media.frames_sampled)}</strong>
                  <span>Frames sampled</span>
                </div>
                <div className="actual-stat">
                  <strong>{text(visual.detection?.total_faces_detected)}</strong>
                  <span>Faces detected</span>
                </div>
                <div className="actual-stat">
                  <strong>{text(visual.faces_used_for_verdict ?? 0)}</strong>
                  <span>Faces scored</span>
                </div>
                <div className="actual-stat">
                  <strong>{text(localization?.frames_flagged ?? 0)}</strong>
                  <span>Frames flagged</span>
                </div>
              </div>
              {visual.quality_warnings?.length > 0 && (
                <ul className="note-list note-list--caveats">
                  {visual.quality_warnings.map((warning, index) => (
                    <li key={index}>{warning}</li>
                  ))}
                </ul>
              )}
            </article>

            <article className="card actual-info-card">
              <Heading eyebrow="MEDIA INFORMATION" title="Video Metadata" />
              <div className="actual-info-list">
                <Row label="Duration" value={seconds(media.duration_seconds)} />
                <Row label="Resolution" value={media.resolution ? `${media.resolution.width} × ${media.resolution.height}` : dash} />
                <Row label="Frame rate" value={media.fps ? `${media.fps} FPS` : dash} />
                <Row label="File size" value={bytes(media.file_size_bytes)} />
                <Row label="Audio track" value={media.has_audio === null || media.has_audio === undefined ? 'Unknown' : media.has_audio ? 'Yes' : 'No'} />
              </div>
            </article>

            <article className="card actual-verdict-card">
              <Heading eyebrow="XCEPTION VISUAL ASSESSMENT" title="Visual Model Score" />
              {visual.status === 'completed' ? (
                <>
                  <div className="probability-bars">
                    <div className="probability-item">
                      <div className="probability-item__heading">
                        <span>Video-level score</span>
                        <strong>{pct(visual.video_fake_score)}</strong>
                      </div>
                      <div className="probability-track">
                        <div className="probability-fill probability-fill--fake" style={{ width: `${Math.max(0, Math.min(100, visual.video_fake_score ?? 0))}%` }} />
                      </div>
                    </div>
                    <div className="probability-item">
                      <div className="probability-item__heading">
                        <span>Mean over all scored faces</span>
                        <strong>{pct(visual.average_fake_probability_all_eligible_faces)}</strong>
                      </div>
                      <div className="probability-track">
                        <div className="probability-fill probability-fill--fake" style={{ width: `${Math.max(0, Math.min(100, visual.average_fake_probability_all_eligible_faces ?? 0))}%` }} />
                      </div>
                    </div>
                  </div>
                  <p className="actual-muted">Basis: {sentence(visual.aggregation_method)}.</p>
                </>
              ) : (
                <p>{visual.reason ?? 'The visual model produced no score for this video.'}</p>
              )}
              <p className="actual-disclaimer">
                Experimental output. These scores are uncalibrated and are not proof of manipulation or authenticity.
              </p>
            </article>
          </div>

          {frames.length > 0 && (
            <article className="card actual-frame-summary">
              <div className="actual-section-heading">
                <div>
                  <span className="result-card__eyebrow">FRAME ANALYSIS</span>
                  <h3>Suspicious Frame Distribution</h3>
                </div>
                <button type="button" className="btn btn--secondary btn--sm" onClick={() => setTab('frames')}>
                  Inspect frames
                </button>
              </div>
              <div className="actual-frame-bar">
                {frames.map((frame, index) => (
                  <div
                    key={`${frame.frame}-${index}`}
                    className={`actual-frame-bar__segment ${frame.status === 'FLAGGED' ? 'flagged' : frame.status === 'NOT_FLAGGED' ? 'clear' : 'unanalyzed'}`}
                    title={`${frame.frame} at ${timestampOf(frame)}: ${statusText(frame.status)}`}
                  />
                ))}
              </div>
              <div className="actual-legend">
                <span><i className="flagged" /> Flagged</span>
                <span><i className="clear" /> Not flagged</span>
                <span><i className="unanalyzed" /> Not analyzed</span>
              </div>
              <p className="actual-disclaimer">
                Frame flags use a provisional {localization.threshold}% threshold that has not been tuned on labelled data. Flags mark frames for
                human review; they do not confirm manipulation.
              </p>
            </article>
          )}
        </div>
      )}

      {/* ============ FRAMES ============ */}
      {tab === 'frames' && (
        <div className="actual-dashboard__content">
          <article className="card actual-frames-panel">
            <Heading eyebrow="VISUAL INSPECTION" title="Frame Localization">
              <p className="actual-muted">
                {localization?.type ? `${sentence(localization.type)}.` : 'Frame-level localization.'} Boxes show detected faces, not
                pixel-level manipulation masks.
              </p>
            </Heading>

            {localization ? (
              <>
                <div className="actual-stat-grid actual-stat-grid--compact">
                  <div className="actual-stat">
                    <strong>{localization.frames_analyzed}</strong>
                    <span>Frames analyzed</span>
                  </div>
                  <div className="actual-stat">
                    <strong>{localization.frames_flagged}</strong>
                    <span>Frames flagged</span>
                  </div>
                  <div className="actual-stat">
                    <strong>{localization.threshold}%</strong>
                    <span>Provisional threshold</span>
                  </div>
                </div>

                <div className="actual-frame-filters">
                  <button type="button" className={!flaggedOnly ? 'active' : ''} onClick={() => setFlaggedOnly(false)}>
                    All frames ({frames.length})
                  </button>
                  <button type="button" className={flaggedOnly ? 'active' : ''} onClick={() => setFlaggedOnly(true)}>
                    Flagged only ({localization.frames_flagged})
                  </button>
                </div>

                <div className="frame-grid actual-frame-grid">
                  {visibleFrames.map((frame, index) => (
                    <button type="button" className="frame-card" key={`${frame.frame}-${index}`} onClick={() => setSelectedFrame(frame)}>
                      <EvidenceImage
                        className="frame-card__img"
                        src={frame.annotated_filename ? evidenceFrameUrl(videoId, frame.annotated_filename) : null}
                        alt={`Annotated evidence for ${frame.frame}`}
                      />
                      <strong>{frame.frame}</strong>
                      <span className={`frame-card__status frame-card__status--${statusClass(frame.status)}`}>{statusText(frame.status)}</span>
                      <span className="frame-card__score">
                        {frame.average_fake_probability !== null && frame.average_fake_probability !== undefined
                          ? `Face score: ${pct(frame.average_fake_probability)}`
                          : 'Not scored'}
                      </span>
                      <span>Timestamp: {timestampOf(frame)}</span>
                      <span>Faces: {frame.faces_detected}</span>
                    </button>
                  ))}
                </div>

                {visibleFrames.length === 0 && (
                  <p className="actual-empty">{flaggedOnly ? 'No frames were flagged.' : 'No frames are available.'}</p>
                )}

                {selectedFrame && (
                  <div className="frame-modal" role="dialog" aria-modal="true" aria-label={`Details for ${selectedFrame.frame}`}>
                    <div className="card actual-frame-modal">
                      <button type="button" className="btn btn--secondary btn--sm" onClick={() => setSelectedFrame(null)}>
                        Close
                      </button>
                      <h3>
                        {selectedFrame.frame} · {timestampOf(selectedFrame)}
                      </h3>
                      <EvidenceImage
                        src={selectedFrame.annotated_filename ? evidenceFrameUrl(videoId, selectedFrame.annotated_filename) : null}
                        alt={`Enlarged annotated ${selectedFrame.frame}`}
                      />
                      <p>
                        <span className={`frame-card__status frame-card__status--${statusClass(selectedFrame.status)}`}>
                          {statusText(selectedFrame.status)}
                        </span>{' '}
                        {selectedFrame.reason}
                      </p>
                      {selectedFrame.faces?.length > 0 && (
                        <ul className="frame-faces">
                          {selectedFrame.faces.map((face) => (
                            <li key={face.crop_filename}>
                              <img src={evidenceCropUrl(videoId, face.crop_filename)} alt={`Face crop ${face.face_id ?? ''}`} loading="lazy" />
                              <div>
                                <strong>
                                  {face.classified ? `Score ${pct(face.fake_probability)}` : 'Not scored'}
                                  {face.track_id !== null && face.track_id !== undefined && ` · track ${face.track_id}`}
                                </strong>
                                <small>
                                  {face.used_for_verdict
                                    ? 'Used for the assessment'
                                    : face.quality?.reasons?.length
                                      ? `Excluded: ${face.quality.reasons.join(', ')}`
                                      : face.classified
                                        ? 'Scored but excluded (low quality)'
                                        : 'Excluded from the assessment'}
                                </small>
                              </div>
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                  </div>
                )}
              </>
            ) : (
              <p className="actual-empty">{visual.reason ?? 'Frame localization is unavailable for this video.'}</p>
            )}

            <p className="actual-disclaimer">
              Flagged frames indicate where a human should look more closely. A frame with no detected face tells you nothing about
              authenticity.
            </p>
          </article>
        </div>
      )}

      {/* ============ AUDIO & SYNC ============ */}
      {tab === 'audio' && (
        <div className="actual-dashboard__content">
          <div className="actual-overview-grid">
            <article className="card actual-info-card">
              <Heading eyebrow="AUDIO PROCESSING" title="Audio Signal Quality" />
              {audio.status === 'no_audio_track' && <p>{audio.reason ?? 'This video has no audio track.'}</p>}
              {audio.status === 'error' && <p>{audio.reason ?? 'Audio analysis failed.'}</p>}
              {quality && metrics && (
                <>
                  <div className="actual-info-list">
                    <Row label="Quality rating" value={sentence(quality.quality_rating)} />
                    <Row label="Duration" value={seconds(quality.audio_duration_seconds)} />
                    <Row label="Sample rate" value={`${quality.sample_rate} Hz`} />
                    <Row label="Average RMS" value={text(metrics.average_rms_energy)} />
                    <Row label="Peak amplitude" value={text(metrics.peak_amplitude)} />
                    <Row label="Silence" value={pct(metrics.silence_percentage)} />
                    <Row label="Clipping" value={pct(metrics.clipping_percentage, 3)} />
                    <Row label="Noise floor" value={metrics.noise_floor_db === null || metrics.noise_floor_db === undefined ? dash : `${metrics.noise_floor_db} dB`} />
                  </div>
                  {quality.warnings?.length > 0 && (
                    <ul className="note-list note-list--caveats">
                      {quality.warnings.map((warning, index) => (
                        <li key={index}>{warning}</li>
                      ))}
                    </ul>
                  )}
                  <p className="actual-disclaimer">
                    These measurements describe recording quality. They are not evidence that audio is real or synthetic.
                  </p>
                </>
              )}
            </article>

            <article className="card actual-info-card">
              <Heading eyebrow="AUDIO AUTHENTICITY" title="Audio Deepfake Detector" />
              <div>
                <Badge tone={detector.available ? 'ok' : 'warning'}>{detector.available ? 'Available' : 'Not available'}</Badge>
              </div>
              {detector.available ? (
                <p>{text(detector.name)}</p>
              ) : (
                <p>
                  {detector.reason ??
                    'No trained audio deepfake detector is installed, so audio authenticity was not assessed and no audio fake score is shown.'}
                </p>
              )}
            </article>

            <article className="card actual-info-card">
              <Heading eyebrow="PRELIMINARY" title="Audio-Visual Consistency" />
              <div>
                <Badge tone={av.status === 'completed' ? 'info' : 'neutral'}>
                  {av.status === 'completed' ? sentence(String(av.result).replace(/_/g, ' ')) : 'Not assessed'}
                </Badge>
              </div>
              <p>{av.interpretation ?? 'Not assessed.'}</p>
              {(av.best_correlation !== undefined || av.face_coverage !== undefined) && (
                <div className="actual-info-list">
                  {av.best_correlation !== undefined && <Row label="Best correlation" value={text(av.best_correlation)} />}
                  {av.best_lag_ms !== undefined && <Row label="Best lag" value={`${av.best_lag_ms} ms`} />}
                  {av.p_value !== undefined && <Row label="Permutation p-value" value={text(av.p_value)} />}
                  {av.face_coverage !== undefined && <Row label="Face visible" value={`${Math.round(av.face_coverage * 100)}% of frames`} />}
                  {av.speech_seconds !== undefined && <Row label="Speech-level audio" value={`${av.speech_seconds} s`} />}
                  {av.analysed_seconds !== undefined && <Row label="Analysed span" value={`${av.analysed_seconds} s`} />}
                </div>
              )}
              <p className="actual-disclaimer">
                Informational only; it never changes the assessment. Compares mouth-region motion with speech energy.
                {av.limitations?.length ? ` Limitations: ${av.limitations.join(' ')}` : ''}
              </p>
            </article>
          </div>
        </div>
      )}

      {/* ============ TECHNICAL ============ */}
      {tab === 'technical' && (
        <div className="actual-dashboard__content">
          {errors.length > 0 && (
            <article className="card actual-technical-card">
              <h3>Processing issues</h3>
              <ul className="note-list note-list--caveats">
                {errors.map((error, index) => (
                  <li key={index}>
                    {error.stage}: {error.message}
                  </li>
                ))}
              </ul>
            </article>
          )}

          <article className="card actual-technical-card">
            <Heading eyebrow="XCEPTION MODEL" title="Model and Validation" />
            <div className="actual-info-list">
              <Row label="Architecture" value={text(model.architecture)} />
              <Row label="Mode" value={text(model.mode)} />
              <Row label="Model state" value={text(model.state)} />
              <Row label="Inference engine" value={text(model.settings?.engine)} />
              <Row label="Checkpoint present" value={model.checkpoint_present ? 'Yes' : 'No'} />
              <Row label="Checkpoint size matches expected" value={model.checkpoint_size_matches_expected === undefined ? dash : model.checkpoint_size_matches_expected ? 'Yes' : 'No'} />
              <Row label="Model available" value={model.available ? 'Yes' : 'No'} />
              <Row label="Held-out validation" value={sentence(validation.status)} />
              <Row label="Face detector" value={text(visual.detection?.detector)} />
            </div>
            {(model.unavailable_reason || model.load_error) && <p className="actual-disclaimer">{model.load_error ?? model.unavailable_reason}</p>}
            {validation.reason && <p className="actual-disclaimer">Validation: {validation.reason}</p>}
            {model.settings && (
              <div className="actual-info-list">
                {settingRows(model.settings).map((row) => (
                  <Row key={row.key} label={row.label} value={`${row.value}${row.unverified ? ' (default, unverified)' : ''}`} />
                ))}
              </div>
            )}
            {model.settings?.engine_note && <p className="actual-disclaimer">{model.settings.engine_note}</p>}
          </article>

          {predictions.length > 0 && (
            <article className="card actual-technical-card">
              <Heading eyebrow="XCEPTION MODEL" title="Individual Face Predictions">
                <p className="actual-muted">{predictions.length} face-crop scores. The label uses a 50% cut-off and is not a calibrated decision.</p>
              </Heading>
              <div className="prediction-list actual-prediction-list">
                {shownPredictions.map((item, index) => (
                  <div className="prediction-row" key={`${item.filename}-${index}`}>
                    <div className="prediction-row__heading">
                      <strong>{item.frame}</strong>
                      <span className={`prediction-badge prediction-badge--${String(item.prediction).toLowerCase()}`}>{item.prediction}</span>
                    </div>
                    <div className="actual-prediction-scores">
                      <span>Fake score: {pct(item.fake_probability)}</span>
                      <span>Real score: {pct(item.real_probability)}</span>
                      <span>{item.used_for_verdict ? 'Used for assessment' : 'Excluded (low quality)'}</span>
                    </div>
                    <div className="probability-track">
                      <div className="probability-fill probability-fill--fake" style={{ width: `${Math.max(0, Math.min(100, item.fake_probability ?? 0))}%` }} />
                    </div>
                  </div>
                ))}
              </div>
              {predictions.length > 5 && (
                <button type="button" className="btn btn--secondary btn--sm actual-expand-button" onClick={() => setShowAll((previous) => !previous)}>
                  {showAll ? 'Show fewer predictions' : `Show all ${predictions.length} predictions`}
                </button>
              )}
            </article>
          )}

          {visual.tracks?.length > 0 && (
            <article className="card actual-technical-card">
              <Heading eyebrow="FACE TRACKS" title="Approximate Face Tracks">
                <p className="actual-muted">Grouped across sampled frames by position; identity is not verified.</p>
              </Heading>
              <div className="simple-table-wrap">
                <table className="simple-table">
                  <thead>
                    <tr>
                      <th>Track</th>
                      <th>Faces</th>
                      <th>Mean</th>
                      <th>Min</th>
                      <th>Max</th>
                      <th>Enough data</th>
                    </tr>
                  </thead>
                  <tbody>
                    {visual.tracks.map((track) => (
                      <tr key={String(track.track_id)}>
                        <td>{text(track.track_id)}</td>
                        <td>{track.faces_analyzed}</td>
                        <td>{pct(track.average_fake_probability)}</td>
                        <td>{pct(track.minimum_fake_probability)}</td>
                        <td>{pct(track.maximum_fake_probability)}</td>
                        <td>{track.sufficient_observations ? 'Yes' : 'No'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </article>
          )}

          {visual.skipped_crops?.length > 0 && (
            <article className="card actual-technical-card">
              <h3>Skipped Face Crops</h3>
              <p className="actual-muted">These crops were not classified by the model.</p>
              <div className="skipped-list">
                {visual.skipped_crops.map((item) => (
                  <div className="skipped-item" key={item.filename}>
                    <strong>{item.filename}</strong>
                    <span>{item.reason}</span>
                  </div>
                ))}
              </div>
            </article>
          )}

          {hasFeatures && (
            <article className="card actual-technical-card">
              <Heading eyebrow="AUDIO PROCESSING" title="Acoustic Feature Analysis" />
              <div className="actual-info-list">
                <Row label="MFCC coefficients" value={features.mfcc_mean.length} />
                <Row label="RMS energy" value={text(features.rms_energy_mean)} />
                <Row label="Zero crossing rate" value={text(features.zero_crossing_rate_mean)} />
                <Row label="Spectral centroid" value={text(features.spectral_centroid_mean)} />
                <Row label="Spectral bandwidth" value={text(features.spectral_bandwidth_mean)} />
                <Row label="Spectral rolloff" value={text(features.spectral_rolloff_mean)} />
              </div>
              <p className="actual-muted">Descriptive features only. They are not used to score authenticity.</p>
            </article>
          )}

          <article className="card actual-technical-card">
            <Heading eyebrow="RUN DETAILS" title="Timings and Settings" />
            <div className="actual-info-list">
              {Object.entries(result.timings_seconds ?? {}).map(([key, value]) => (
                <Row key={key} label={`Time: ${key.replace(/_/g, ' ')}`} value={seconds(value)} />
              ))}
              <Row label="Device" value={text(result.environment?.device)} />
              <Row label="Schema version" value={text(result.schema_version)} />
              <Row label="Generated" value={text(result.generated_at)} />
            </div>
            {fusion.thresholds && (
              <details className="model-limitations">
                <summary>Fusion thresholds ({fusion.thresholds.status})</summary>
                <ul>
                  {Object.entries(fusion.thresholds)
                    .filter(([key]) => key !== 'status')
                    .map(([key, value]) => (
                      <li key={key}>
                        {key.replace(/_/g, ' ')}: {text(value)}
                      </li>
                    ))}
                </ul>
              </details>
            )}
          </article>

          <article className="card actual-technical-card">
            <details className="model-limitations">
              <summary>Limitations and methodology</summary>
              <ul>
                {(visual.limitations?.length ? visual.limitations : ['Visual limitations were not reported for this run.']).map((item, index) => (
                  <li key={index}>{item}</li>
                ))}
                <li>{fusion.method}</li>
                <li>This analysis does not perform pixel-level manipulation localization.</li>
              </ul>
            </details>
          </article>

          <p className="actual-disclaimer">
            <Info size={14} aria-hidden="true" /> VeriModal is a research prototype. Do not use its output as the sole basis for legal, journalistic
            or disciplinary decisions.
          </p>
        </div>
      )}
    </section>
  );
}
