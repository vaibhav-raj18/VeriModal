import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { Download, Play, Upload, FileVideo } from 'lucide-react';
import PageHeader from '../components/ui/PageHeader.jsx';
import VideoInputPanel from '../components/analysis/VideoInputPanel.jsx';
import SelectedVideoCard from '../components/analysis/SelectedVideoCard.jsx';
import ForensicTimeline from '../components/analysis/ForensicTimeline.jsx';
import AnalysisProgress from '../components/analysis/AnalysisProgress.jsx';
import AuthenticityReport from '../components/analysis/AuthenticityReport.jsx';
import '../styles/actual-dashboard.css';
import { SAMPLES, getSample } from '../data/samples.js';
import '../styles/analysis.css';
import { ANALYSIS_STAGES } from '../data/pipeline.js';
import { useToast } from '../context/ToastContext.jsx';
import { createReport, downloadJson, isVideoFile, pickProfileForFile } from '../utils/analysis.js';
import {
  analyzeUploadedVideo,
  getAnnotatedFrameUrl
} from '../services/api.js';

const STAGE_MS = 700;
const RUN_MS = ANALYSIS_STAGES.length * STAGE_MS + 250;
const FALLBACK_DURATION = 60;

export default function VideoAnalysis() {
  const { notify } = useToast();
  const [searchParams] = useSearchParams();
  const sampleParam = searchParams.get('sample');

  const [sampleId, setSampleId] = useState(() => getSample(sampleParam)?.id ?? SAMPLES[0].id);
  const [upload, setUpload] = useState(null); // { file, url, meta, previewFailed }
  const [phase, setPhase] = useState('idle'); // 'idle' | 'running' | 'done'
  const [completed, setCompleted] = useState(0);
  const [report, setReport] = useState(null);
  const [backendResult, setBackendResult] = useState(null);
  const [selectedFrame, setSelectedFrame] = useState(null);
  const [showFlaggedOnly, setShowFlaggedOnly] = useState(false);
  const [activeSegmentId, setActiveSegmentId] = useState(null);
  const [activeResultTab, setActiveResultTab] = useState('overview');
  const [showAllPredictions, setShowAllPredictions] = useState(false);

  const timers = useRef([]);
  const videoRef = useRef(null);
  const uploadUrl = useRef(null);

  const clearTimers = useCallback(() => {
    timers.current.forEach(clearTimeout);
    timers.current = [];
  }, []);

  const resetRun = useCallback(() => {
  clearTimers();
  setPhase('idle');
  setCompleted(0);
  setReport(null);
  setBackendResult(null);
  setActiveSegmentId(null);
  setSelectedFrame(null);
  setShowFlaggedOnly(false);
}, [clearTimers]);

  const releaseUpload = useCallback(() => {
    if (uploadUrl.current) URL.revokeObjectURL(uploadUrl.current);
    uploadUrl.current = null;
  }, []);

  // Stop timers and free the preview URL when leaving the page.
  useEffect(
    () => () => {
      clearTimers();
      releaseUpload();
    },
    [clearTimers, releaseUpload],
  );

  // Arriving from the sample library (/analysis?sample=...) preselects that clip.
  useEffect(() => {
    const sample = getSample(sampleParam);
    if (!sample) return;
    releaseUpload();
    setUpload(null);
    setSampleId(sample.id);
    resetRun();
  }, [sampleParam, releaseUpload, resetRun]);

  const sample = getSample(sampleId) ?? SAMPLES[0];

  const info = useMemo(() => {
    if (upload) {
      const { file, meta, url, previewFailed } = upload;
      return {
        kind: 'upload',
        name: file.name,
        source: 'Local upload',
        previewUrl: previewFailed ? null : url,
        duration: meta?.duration ?? null,
        resolution: meta?.width ? `${meta.width} × ${meta.height}` : null,
        frameRate: null,
        format: file.type || file.name.split('.').pop().toUpperCase(),
        sizeBytes: file.size,
      };
    }
    return {
      kind: 'sample',
      name: sample.fileName,
      source: sample.source,
      previewUrl: null,
      duration: sample.metadata.duration,
      resolution: sample.metadata.resolution,
      frameRate: sample.metadata.frameRate,
      format: sample.metadata.format,
      sizeBytes: sample.metadata.sizeBytes,
    };
  }, [upload, sample]);

  const handleSelectSample = (id) => {
    releaseUpload();
    setUpload(null);
    setSampleId(id);
    resetRun();
  };

  const handleUpload = (file) => {
    if (!isVideoFile(file)) {
      notify({ tone: 'warning', title: 'That is not a video file', message: `“${file.name}” could not be used. Choose an MP4, MOV, WebM or similar file.` });
      return;
    }
    releaseUpload();
    const url = URL.createObjectURL(file);
    uploadUrl.current = url;
    setUpload({ file, url, meta: null, previewFailed: false });
    resetRun();
    notify({ tone: 'info', title: 'Video selected', message: file.name });
  };

  const handleClearUpload = () => {
    releaseUpload();
    setUpload(null);
    resetRun();
  };

  const handleVideoMetadata = (event) => {
    const { duration, videoWidth, videoHeight } = event.currentTarget;
    setUpload((current) =>
      current ? { ...current, meta: { duration: Number.isFinite(duration) ? duration : null, width: videoWidth, height: videoHeight } } : current,
    );
  };

  const handleVideoError = () => {
    setUpload((current) => (current ? { ...current, previewFailed: true } : current));
    notify({ tone: 'warning', title: 'Preview unavailable', message: 'Your browser cannot play this format. The demo analysis still works.' });
  };

 
const runAnalysis = async () => {
  if (phase === 'running') return;

  clearTimers();

  setReport(null);
  setBackendResult(null);
  setActiveSegmentId(null);
  setCompleted(0);
  setPhase('running');

  const snapshot = {
    name: info.name,
    kind: info.kind,
    duration: info.duration,
  };

  notify({
    tone: 'info',
    title: 'Analysis started',
    message: `Processing ${snapshot.name}.`,
  });

  document.getElementById('forensic-timeline')?.scrollIntoView({
    behavior: 'smooth',
    block: 'start',
  });

  try {
    if (upload) {
      const result = await analyzeUploadedVideo(upload.file, () => {
        setCompleted((previous) => previous + 1);
      });

      setBackendResult(result);
      setPhase('done');

      notify({
        tone: 'success',
        title: 'Processing complete',
        message: 'Real video and forensic features extracted successfully.',
        duration: 7000,
      });
    } else {
      const next = createReport({
        profile: sample,
        inputName: snapshot.name,
        inputKind: snapshot.kind,
        actualDuration: snapshot.duration,
      });

      setReport(next);
      setPhase('done');

      notify({
        tone: next.verdict === 'AUTHENTIC' ? 'success' : 'warning',
        title: 'Demo analysis complete',
        message: `${snapshot.name}: sample report generated.`,
        duration: 7000,
      });
    }
  } catch (error) {
    setPhase('idle');

    notify({
      tone: 'warning',
      title: 'Analysis failed',
      message: error.message || 'Unable to process this video.',
      duration: 7000,
    });
  }
};


  const cancelAnalysis = () => {
    resetRun();
    notify({ tone: 'info', title: 'Analysis cancelled', message: 'No report was generated.' });
  };

  
const exportReport = () => {
  // Export actual backend processing results for uploaded videos.
  if (backendResult) {
    const filename = backendResult.upload.original_filename;
    const slug = filename
      .replace(/\.[^.]+$/, '')
      .replace(/[^a-z0-9]+/gi, '-')
      .toLowerCase();

    const exportData = {
      project: 'VeriModal Deepfake Intelligence',
      report_type: 'Actual Backend Processing Report',
      generated_at: new Date().toISOString(),
      original_filename: filename,
      video_id: backendResult.videoId,

      processing_results: {
        video_metadata: backendResult.inspection,
        face_detection: backendResult.faces,
        visual_feature_analysis: backendResult.visual,
        audio_extraction: backendResult.audio,
        acoustic_features: backendResult.audioFeatures,
        audio_quality_analysis: backendResult.audioQuality,
        audio_error: backendResult.audioError,
      },

      classification: backendResult.classification ?? {
  classification_performed: false,
  video_assessment: null,
  explanation: 'Experimental Xception classification based on detected face crops. Model scores are not calibrated confidence values or definitive proof of authenticity.',
},
    };

    downloadJson(`verimodal-real-report-${slug}.json`, exportData);

    notify({
      tone: 'success',
      title: 'Real report exported',
      message: 'Backend processing results saved as JSON.',
    });

    return;
  }

  // Keep the existing demo report export working.
  if (!report) return;

  const slug = report.input.name
    .replace(/\.[^.]+$/, '')
    .replace(/[^a-z0-9]+/gi, '-')
    .toLowerCase();

  downloadJson(`verimodal-report-${slug}.json`, report);

  notify({
    tone: 'success',
    title: 'Demo report exported',
    message: 'The sample JSON report was saved to your downloads.',
  });
};


  // Clicking a marker on the timeline: highlight it, seek an uploaded clip, scroll to the details.
  const selectFromTimeline = (segment) => {
    setActiveSegmentId(segment.id);
    if (videoRef.current && upload) videoRef.current.currentTime = segment.start;
    document.getElementById(`segment-${segment.id}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  };

  const showOnTimeline = (segment) => {
    setActiveSegmentId(segment.id);
    if (videoRef.current && upload) videoRef.current.currentTime = segment.start;
    document.getElementById('forensic-timeline')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  };

  const timelineDuration = report?.duration ?? info.duration ?? FALLBACK_DURATION;
  const statusText =
    phase === 'running'
      ? `Analysis running: ${ANALYSIS_STAGES[Math.min(completed, ANALYSIS_STAGES.length - 1)]}`
      : phase === 'done' && report
        ? `Analysis complete. Verdict ${report.verdict}, score ${report.overallScore.toFixed(1)} out of 100.`
        : '';

  return (
    <>
      <PageHeader title="Video analysis">
        Pick a clip, run the demo analysis, and read the authenticity report with any suspicious segments it flags.
      </PageHeader>

      <p className="sr-only" role="status" aria-live="polite">
        {statusText}
      </p>

      <div className="analysis-grid">
        <VideoInputPanel
          samples={SAMPLES}
          selectedSampleId={sampleId}
          upload={upload}
          running={phase === 'running'}
          onSelectSample={handleSelectSample}
          onUpload={handleUpload}
          onClearUpload={handleClearUpload}
          onRun={runAnalysis}
        />
        <SelectedVideoCard
          info={info}
          phase={phase}
          report={report}
          videoRef={videoRef}
          onVideoMetadata={handleVideoMetadata}
          onVideoError={handleVideoError}
        />
      </div>

      {!upload && (
  <section className="card timeline-card" id="forensic-timeline" aria-labelledby="timeline-title">
        <header className="card__head">
          <h2 id="timeline-title" className="card__title-lg">
            Forensic timeline
          </h2>
          <span className="card__hint">{info.name}</span>
        </header>
        <ForensicTimeline
          duration={timelineDuration}
          segments={report?.segments ?? []}
          breakdown={report?.breakdown}
          seed={report ? `${report.input.name}:${report.profileId}` : 'idle'}
          status={phase}
          runMs={RUN_MS}
          activeId={activeSegmentId}
          onSelect={selectFromTimeline}
        />
      </section>
)}
      {phase === 'running' && <AnalysisProgress stages={ANALYSIS_STAGES} completed={completed} onCancel={cancelAnalysis} />}

      {phase === 'done' && report && (
        <AuthenticityReport
          report={report}
          activeSegmentId={activeSegmentId}
          onShowOnTimeline={showOnTimeline}
          onExport={exportReport}
        />
      )}


{phase === 'done' && backendResult && (
  <section className="report actual-dashboard">
    {(() => {
      const classification = backendResult.classification;
      const localization = classification?.frame_localization;
      const predictions = classification?.predictions ?? [];
      const skippedCrops = classification?.skipped_crops ?? [];
      const metadata = backendResult.inspection.metadata;
      const audioQuality = backendResult.audioQuality;
      const audioMetrics = audioQuality?.quality_metrics;
      const acoustic = backendResult.audioFeatures?.features;

      const visibleFrames = localization
        ? localization.frames.filter(frame =>
            showFlaggedOnly ? frame.status === 'FLAGGED' : true
          )
        : [];

      const displayedPredictions = showAllPredictions
        ? predictions
        : predictions.slice(0, 5);

      return (
        <>
          {/* Dashboard header */}
          <header className="report__head actual-dashboard__header">
            <div>
              <span className="result-card__eyebrow">VERIMODAL FORENSIC REPORT</span>
              <h2>Analysis Results</h2>
              <p className="report__file">
                {backendResult.upload.original_filename}
              </p>
            </div>

            <div className="report__actions">
              <span className="badge badge--success">Processing complete</span>
              <button
                type="button"
                className="btn btn--secondary btn--sm"
                onClick={exportReport}
              >
                <Download size={15} aria-hidden="true" />
                Export JSON
              </button>
            </div>
          </header>

          {/* Navigation tabs */}
          <nav className="actual-dashboard__tabs" aria-label="Analysis result sections">
            <button
              type="button"
              className={activeResultTab === 'overview' ? 'active' : ''}
              onClick={() => setActiveResultTab('overview')}
            >
              Overview
            </button>

            <button
              type="button"
              className={activeResultTab === 'frames' ? 'active' : ''}
              onClick={() => setActiveResultTab('frames')}
            >
              Frames
              {localization && (
                <span>{localization.frames_flagged}</span>
              )}
            </button>

            <button
              type="button"
              className={activeResultTab === 'technical' ? 'active' : ''}
              onClick={() => setActiveResultTab('technical')}
            >
              Technical
            </button>
          </nav>

          {/* OVERVIEW TAB */}
          {activeResultTab === 'overview' && (
            <div className="actual-dashboard__content">
              <div className="actual-overview-grid">

                {/* Classification summary */}
                <article className="card actual-verdict-card">
                  <div className="actual-section-heading">
                    <div>
                      <span className="result-card__eyebrow">XCEPTION VISUAL ASSESSMENT</span>
                      <h3>Video Classification</h3>
                    </div>
                    <span className="result-card__model">XCEPTION</span>
                  </div>

                  {classification ? (
                    <>
                      <div className="actual-verdict">
                        <div>
                          <span className="actual-muted">Model assessment</span>
                          <h2>{classification.video_assessment}</h2>
                        </div>

                        <div className="actual-score">
                          <strong>{classification.average_fake_probability}%</strong>
                          <span>Average fake score</span>
                        </div>
                      </div>

                      <div className="probability-bars">
                        <div className="probability-item">
                          <div className="probability-item__heading">
                            <span>Fake probability</span>
                            <strong>{classification.average_fake_probability}%</strong>
                          </div>
                          <div className="probability-track">
                            <div
                              className="probability-fill probability-fill--fake"
                              style={{
                                width: `${classification.average_fake_probability}%`
                              }}
                            />
                          </div>
                        </div>

                        <div className="probability-item">
                          <div className="probability-item__heading">
                            <span>Real probability</span>
                            <strong>{classification.average_real_probability}%</strong>
                          </div>
                          <div className="probability-track">
                            <div
                              className="probability-fill probability-fill--real"
                              style={{
                                width: `${classification.average_real_probability}%`
                              }}
                            />
                          </div>
                        </div>
                      </div>

                      <p className="actual-disclaimer">
                        Experimental model output. Scores are not calibrated
                        confidence values or definitive proof of manipulation.
                      </p>
                    </>
                  ) : (
                    <p>Classification results are unavailable.</p>
                  )}
                </article>

                {/* Detection statistics */}
                <article className="card actual-stats-card">
                  <div className="actual-section-heading">
                    <div>
                      <span className="result-card__eyebrow">DETECTION SUMMARY</span>
                      <h3>Processing Statistics</h3>
                    </div>
                  </div>

                  <div className="actual-stat-grid">
                    <div className="actual-stat">
                      <strong>{backendResult.inspection.extracted_frame_count}</strong>
                      <span>Frames extracted</span>
                    </div>

                    <div className="actual-stat">
                      <strong>{backendResult.faces.total_faces_detected}</strong>
                      <span>Faces detected</span>
                    </div>

                    <div className="actual-stat">
                      <strong>{classification?.faces_classified ?? 0}</strong>
                      <span>Faces classified</span>
                    </div>

                    <div className="actual-stat">
                      <strong>{localization?.frames_flagged ?? 0}</strong>
                      <span>Frames flagged</span>
                    </div>
                  </div>
                </article>

                {/* Video metadata */}
                <article className="card actual-info-card">
                  <div className="actual-section-heading">
                    <div>
                      <span className="result-card__eyebrow">MEDIA INFORMATION</span>
                      <h3>Video Metadata</h3>
                    </div>
                  </div>

                  <div className="actual-info-list">
                    <div>
                      <span>Duration</span>
                      <strong>{metadata.duration_seconds} sec</strong>
                    </div>
                    <div>
                      <span>Resolution</span>
                      <strong>
                        {metadata.resolution.width} × {metadata.resolution.height}
                      </strong>
                    </div>
                    <div>
                      <span>Frame rate</span>
                      <strong>{metadata.fps} FPS</strong>
                    </div>
                    <div>
                      <span>Frames extracted</span>
                      <strong>{backendResult.inspection.extracted_frame_count}</strong>
                    </div>
                    <div>
                      <span>Frames analyzed</span>
                      <strong>{backendResult.faces.frames_analyzed}</strong>
                    </div>
                  </div>
                </article>

                {/* Audio summary */}
                <article className="card actual-info-card">
                  <div className="actual-section-heading">
                    <div>
                      <span className="result-card__eyebrow">AUDIO PROCESSING</span>
                      <h3>Audio Quality</h3>
                    </div>
                  </div>

                  {audioQuality && audioMetrics ? (
                    <div className="actual-info-list">
                      <div>
                        <span>Duration</span>
                        <strong>{audioQuality.audio_duration_seconds} sec</strong>
                      </div>
                      <div>
                        <span>Sample rate</span>
                        <strong>{audioQuality.sample_rate} Hz</strong>
                      </div>
                      <div>
                        <span>Average RMS</span>
                        <strong>{audioMetrics.average_rms_energy}</strong>
                      </div>
                      <div>
                        <span>Silence</span>
                        <strong>{audioMetrics.silence_percentage}%</strong>
                      </div>
                      <div>
                        <span>Clipping</span>
                        <strong>{audioMetrics.clipping_percentage}%</strong>
                      </div>
                    </div>
                  ) : (
                    <p>Audio quality information is unavailable.</p>
                  )}

                  {backendResult.audioError && (
                    <p className="actual-disclaimer">
                      Audio warning: {backendResult.audioError}
                    </p>
                  )}
                </article>
              </div>

              {/* Frame distribution */}
              {localization && (
                <article className="card actual-frame-summary">
                  <div className="actual-section-heading">
                    <div>
                      <span className="result-card__eyebrow">FRAME ANALYSIS</span>
                      <h3>Suspicious Frame Distribution</h3>
                    </div>
                    <button
                      type="button"
                      className="btn btn--secondary btn--sm"
                      onClick={() => setActiveResultTab('frames')}
                    >
                      Inspect frames
                    </button>
                  </div>

                  <div className="actual-frame-bar">
                    {localization.frames.map((frame, index) => (
                      <div
                        key={`${frame.frame}-${index}`}
                        className={`actual-frame-bar__segment ${
                          frame.status === 'FLAGGED' ? 'flagged' :
                          frame.status === 'NOT_FLAGGED' ? 'clear' : 'unanalyzed'
                        }`}
                        title={`${frame.frame}: ${frame.status}`}
                      />
                    ))}
                  </div>

                  <div className="actual-legend">
                    <span><i className="flagged" /> Flagged</span>
                    <span><i className="clear" /> Not flagged</span>
                    <span><i className="unanalyzed" /> Not analyzed</span>
                  </div>

                  <p className="actual-disclaimer">
                    Frame flags are based on experimental face-crop scores
                    using a {localization.threshold}% threshold.
                  </p>
                </article>
              )}
            </div>
          )}

          {/* FRAMES TAB */}
          {activeResultTab === 'frames' && (
            <div className="actual-dashboard__content">
              <article className="card actual-frames-panel">
                <div className="actual-section-heading">
                  <div>
                    <span className="result-card__eyebrow">VISUAL INSPECTION</span>
                    <h3>Frame Localization</h3>
                    <p className="actual-muted">
                      Inspect extracted frames and their face-detection annotations.
                    </p>
                  </div>
                </div>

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
                        <span>Experimental threshold</span>
                      </div>
                    </div>

                    <div className="actual-frame-filters">
                      <button
                        type="button"
                        className={!showFlaggedOnly ? 'active' : ''}
                        onClick={() => setShowFlaggedOnly(false)}
                      >
                        All frames ({localization.frames.length})
                      </button>
                      <button
                        type="button"
                        className={showFlaggedOnly ? 'active' : ''}
                        onClick={() => setShowFlaggedOnly(true)}
                      >
                        Flagged only ({localization.frames_flagged})
                      </button>
                    </div>

                    <div className="frame-grid actual-frame-grid">
                      {visibleFrames.map((frame, index) => {
                        const frameInfo =
                          backendResult.inspection.frames.find(
                            item => item.filename === frame.frame
                          );

                        return (
                          <button
                            type="button"
                            className="frame-card"
                            key={`${frame.frame}-${index}`}
                            onClick={() => setSelectedFrame(frame)}
                          >
                            <img
                              src={getAnnotatedFrameUrl(
                                backendResult.videoId,
                                frame.annotated_filename
                              )}
                              alt={`Face detection annotation for ${frame.frame}`}
                            />

                            <strong>{frame.frame}</strong>

                            <span className={`frame-card__status frame-card__status--${frame.status.toLowerCase().replace('_', '-')}`}>
                              {frame.status.replace('_', ' ')}
                            </span>

                            <span className="frame-card__score">
                              {frame.average_fake_probability != null
                                ? `Fake score: ${frame.average_fake_probability}%`
                                : 'Not analyzed'}
                            </span>

                            <span>
                              Timestamp: {frameInfo?.timestamp_seconds ?? 'N/A'} sec
                            </span>

                            <span>Faces: {frame.faces_detected}</span>
                          </button>
                        );
                      })}
                    </div>

                    {visibleFrames.length === 0 && (
                      <p className="actual-empty">
                        No flagged frames found.
                      </p>
                    )}

                    {selectedFrame && (
                      <div className="frame-modal">
                        <div className="card actual-frame-modal">
                          <button
                            type="button"
                            className="btn btn--secondary btn--sm"
                            onClick={() => setSelectedFrame(null)}
                          >
                            Close
                          </button>

                          <h3>{selectedFrame.frame}</h3>

                          <img
                            src={getAnnotatedFrameUrl(
                              backendResult.videoId,
                              selectedFrame.annotated_filename
                            )}
                            alt={`Enlarged annotated ${selectedFrame.frame}`}
                          />

                          <p>Status: {selectedFrame.status}</p>
                          <p>
                            Fake probability:{' '}
                            {selectedFrame.average_fake_probability ?? 'N/A'}%
                          </p>
                        </div>
                      </div>
                    )}
                  </>
                ) : (
                  <p>Frame localization results are unavailable.</p>
                )}

                <p className="actual-disclaimer">
                  Flagged frames indicate areas requiring further investigation.
                  They do not confirm manipulation.
                </p>
              </article>
            </div>
          )}

          {/* TECHNICAL TAB */}
          {activeResultTab === 'technical' && (
            <div className="actual-dashboard__content">

              {/* Individual predictions */}
              {classification && (
                <article className="card actual-technical-card">
                  <div className="actual-section-heading">
                    <div>
                      <span className="result-card__eyebrow">XCEPTION MODEL</span>
                      <h3>Individual Face Predictions</h3>
                      <p className="actual-muted">
                        {predictions.length} face-crop predictions available.
                      </p>
                    </div>
                  </div>

                  <div className="actual-info-list">
                    <div>
                      <span>Model</span>
                      <strong>{classification.model}</strong>
                    </div>
                    <div>
                      <span>Architecture</span>
                      <strong>{classification.architecture}</strong>
                    </div>
                    <div>
                      <span>Faces classified</span>
                      <strong>{classification.faces_classified}</strong>
                    </div>
                    <div>
                      <span>Faces skipped</span>
                      <strong>{classification.faces_skipped}</strong>
                    </div>
                  </div>

                  <div className="prediction-list actual-prediction-list">
                    {displayedPredictions.map((item, index) => (
                      <div className="prediction-row" key={`${item.filename}-${index}`}>
                        <div className="prediction-row__heading">
                          <strong>{item.frame}</strong>
                          <span className={`prediction-badge prediction-badge--${item.prediction.toLowerCase()}`}>
                            {item.prediction}
                          </span>
                        </div>

                        <div className="actual-prediction-scores">
                          <span>Fake: {item.fake_probability}%</span>
                          <span>Real: {item.real_probability}%</span>
                          <span>
                            Crop: {item.input_dimensions.width} × {item.input_dimensions.height}
                          </span>
                        </div>

                        <div className="probability-track">
                          <div
                            className="probability-fill probability-fill--fake"
                            style={{ width: `${item.fake_probability}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>

                  {predictions.length > 5 && (
                    <button
                      type="button"
                      className="btn btn--secondary btn--sm actual-expand-button"
                      onClick={() => setShowAllPredictions(previous => !previous)}
                    >
                      {showAllPredictions
                        ? 'Show fewer predictions'
                        : `Show all ${predictions.length} predictions`}
                    </button>
                  )}
                </article>
              )}

              {/* Skipped crops */}
              {skippedCrops.length > 0 && (
                <article className="card actual-technical-card">
                  <h3>Skipped Face Crops</h3>
                  <p className="actual-muted">
                    These crops were not classified by the model.
                  </p>

                  <div className="skipped-list">
                    {skippedCrops.map(item => (
                      <div className="skipped-item" key={item.filename}>
                        <strong>{item.filename}</strong>
                        <span>{item.reason}</span>
                      </div>
                    ))}
                  </div>
                </article>
              )}

              {/* Visual features */}
              <article className="card actual-technical-card">
                <span className="result-card__eyebrow">VISUAL PROCESSING</span>
                <h3>Visual Feature Analysis</h3>

                <div className="actual-info-list">
                  <div>
                    <span>Faces analyzed</span>
                    <strong>{backendResult.visual.faces_analyzed}</strong>
                  </div>
                  <div>
                    <span>Low-quality crops</span>
                    <strong>{backendResult.visual.low_quality_crops}</strong>
                  </div>
                  <div>
                    <span>Brightness</span>
                    <strong>{backendResult.visual.average_features.brightness}</strong>
                  </div>
                  <div>
                    <span>Contrast</span>
                    <strong>{backendResult.visual.average_features.contrast}</strong>
                  </div>
                  <div>
                    <span>Sharpness</span>
                    <strong>{backendResult.visual.average_features.sharpness}</strong>
                  </div>
                  <div>
                    <span>Edge density</span>
                    <strong>{backendResult.visual.average_features.edge_density}</strong>
                  </div>
                </div>
              </article>

              {/* Acoustic features */}
              {acoustic && (
                <article className="card actual-technical-card">
                  <span className="result-card__eyebrow">AUDIO PROCESSING</span>
                  <h3>Acoustic Feature Analysis</h3>

                  <div className="actual-info-list">
                    <div>
                      <span>MFCC coefficients</span>
                      <strong>{acoustic.mfcc_mean.length}</strong>
                    </div>
                    <div>
                      <span>RMS energy</span>
                      <strong>{acoustic.rms_energy_mean}</strong>
                    </div>
                    <div>
                      <span>Zero crossing rate</span>
                      <strong>{acoustic.zero_crossing_rate_mean}</strong>
                    </div>
                    <div>
                      <span>Spectral centroid</span>
                      <strong>{acoustic.spectral_centroid_mean}</strong>
                    </div>
                    <div>
                      <span>Spectral bandwidth</span>
                      <strong>{acoustic.spectral_bandwidth_mean}</strong>
                    </div>
                    <div>
                      <span>Spectral rolloff</span>
                      <strong>{acoustic.spectral_rolloff_mean}</strong>
                    </div>
                  </div>
                </article>
              )}

              {/* Model limitations */}
              {classification && (
                <article className="card actual-technical-card">
                  <details className="model-limitations" open={false}>
                    <summary>Model limitations and methodology</summary>
                    <ul>
                      {(classification.limitations?.filter(
                        item => typeof item === 'string' && item.trim().length > 0
                      ).length
                        ? classification.limitations.filter(
                            item => typeof item === 'string' && item.trim().length > 0
                          )
                        : [
                          [
  'The model was trained on FaceForensics++ and Celeb-DF v2 datasets.',
  'Face crops are extracted using MTCNN.',
  'Input faces are resized to 224 × 224 and ImageNet-normalized.',
  'Model scores are experimental and are not calibrated confidence values.',
  'Performance on unseen manipulation methods is not guaranteed.',
  'The system analyzes sampled face crops and does not perform pixel-level localization.'
]    
                        ]
                      ).map((item, index) => (
                        <li key={index}>{item}</li>
                      ))}
                    </ul>
                  </details>
                </article>
              )}

              <p className="actual-disclaimer">
                Xception predictions are experimental visual deepfake assessments.
                Audio features are extracted separately and are not currently used
                in multimodal classification or audio-video synchronization analysis.
                The system does not perform pixel-level manipulation localization.
              </p>
            </div>
          )}
        </>
      );
    })()}
  </section>
)}


      {phase === 'idle' && (
        <section className="card empty-report">
          <Play size={22} aria-hidden="true" />
          <div>
            <h2>No report yet</h2>
            <p>Select a clip and choose Run Demo Analysis. The score, modality breakdown and suspicious segments will appear here.</p>
          </div>
        </section>
      )}
    </>
  );
}
