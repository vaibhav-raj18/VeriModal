import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { Play, RotateCcw } from 'lucide-react';
import PageHeader from '../components/ui/PageHeader.jsx';
import Alert from '../components/ui/Alert.jsx';
import VideoInputPanel from '../components/analysis/VideoInputPanel.jsx';
import SelectedVideoCard from '../components/analysis/SelectedVideoCard.jsx';
import ForensicTimeline from '../components/analysis/ForensicTimeline.jsx';
import AnalysisProgress from '../components/analysis/AnalysisProgress.jsx';
import AuthenticityReport from '../components/analysis/AuthenticityReport.jsx';
import BackendReport from '../components/analysis/BackendReport.jsx';
import '../styles/analysis.css';
import { SAMPLES, getSample } from '../data/samples.js';
import { BACKEND_STAGE_LABELS } from '../data/pipeline.js';
import { useToast } from '../context/ToastContext.jsx';
import { useBackend } from '../context/BackendContext.jsx';
import { useAnalysisJob } from '../hooks/useAnalysisJob.js';
import { deleteAnalysis } from '../services/api.js';
import { createReport, downloadJson, isVideoFile } from '../utils/analysis.js';

const FALLBACK_DURATION = 60;

const slugOf = (name) =>
  String(name || 'video')
    .replace(/\.[^.]+$/, '')
    .replace(/[^a-z0-9]+/gi, '-')
    .replace(/^-+|-+$/g, '')
    .toLowerCase() || 'video';

export default function VideoAnalysis() {
  const { notify } = useToast();
  const backend = useBackend();
  const job = useAnalysisJob();
  const [searchParams] = useSearchParams();
  const sampleParam = searchParams.get('sample');

  const [sampleId, setSampleId] = useState(() => getSample(sampleParam)?.id ?? SAMPLES[0].id);
  const [upload, setUpload] = useState(null); // { file, url, meta, previewFailed }
  const [report, setReport] = useState(null); // illustrative sample report only
  const [activeSegmentId, setActiveSegmentId] = useState(null);
  const [deleting, setDeleting] = useState(false);

  const videoRef = useRef(null);
  const uploadUrl = useRef(null);
  const previousPhase = useRef('idle');

  const running = job.phase === 'uploading' || job.phase === 'analyzing';

  const releaseUpload = useCallback(() => {
    if (uploadUrl.current) URL.revokeObjectURL(uploadUrl.current);
    uploadUrl.current = null;
  }, []);

  useEffect(() => releaseUpload, [releaseUpload]);

  // Arriving from the sample library (/analysis?sample=...) preselects that illustrative sample.
  useEffect(() => {
    const sample = getSample(sampleParam);
    if (!sample) return;
    releaseUpload();
    setUpload(null);
    setSampleId(sample.id);
    setReport(null);
    setActiveSegmentId(null);
    job.reset();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sampleParam, releaseUpload]);

  // Tell the user when a real analysis finishes, fails or is cancelled.
  useEffect(() => {
    if (previousPhase.current === job.phase) return;
    previousPhase.current = job.phase;
    if (job.phase === 'done') {
      const verdict = job.result?.fusion?.verdict_label ?? 'Analysis complete';
      notify({ tone: 'success', title: 'Analysis complete', message: verdict, duration: 7000 });
    } else if (job.phase === 'failed') {
      notify({ tone: 'danger', title: 'Analysis failed', message: job.error?.message ?? 'Unable to analyse this video.', duration: 9000 });
    } else if (job.phase === 'cancelled') {
      notify({ tone: 'info', title: 'Analysis cancelled', message: 'No report was generated.' });
    }
  }, [job.phase, job.result, job.error, notify]);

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

  const clearOutputs = () => {
    setReport(null);
    setActiveSegmentId(null);
    job.reset();
  };

  const handleSelectSample = (id) => {
    releaseUpload();
    setUpload(null);
    setSampleId(id);
    clearOutputs();
  };

  const handleUpload = (file) => {
    if (running) return;
    if (!isVideoFile(file)) {
      notify({ tone: 'warning', title: 'That is not a video file', message: `“${file.name}” could not be used. Choose an MP4, MOV, WebM or similar file.` });
      return;
    }
    releaseUpload();
    const url = URL.createObjectURL(file);
    uploadUrl.current = url;
    setUpload({ file, url, meta: null, previewFailed: false });
    clearOutputs();
    notify({ tone: 'info', title: 'Video selected', message: file.name });
  };

  const handleClearUpload = () => {
    if (running) return;
    releaseUpload();
    setUpload(null);
    clearOutputs();
  };

  const handleVideoMetadata = (event) => {
    const { duration, videoWidth, videoHeight } = event.currentTarget;
    setUpload((current) =>
      current ? { ...current, meta: { duration: Number.isFinite(duration) ? duration : null, width: videoWidth, height: videoHeight } } : current,
    );
  };

  const handleVideoError = () => {
    setUpload((current) => (current ? { ...current, previewFailed: true } : current));
    notify({ tone: 'warning', title: 'Preview unavailable', message: 'Your browser cannot play this format. The backend may still be able to analyse it.' });
  };

  const runAnalysis = () => {
    if (running) return;
    if (upload) {
      setReport(null);
      job.start(upload.file);
      return;
    }
    // No upload selected: open the illustrative sample report (no analysis happens).
    setReport(createReport({ profile: sample, inputName: sample.fileName }));
    setActiveSegmentId(null);
    notify({ tone: 'info', title: 'Sample report opened', message: 'This is fixed demo data, not an analysis.', duration: 6000 });
  };

  const exportSampleReport = () => {
    if (!report) return;
    downloadJson(`verimodal-sample-report-${slugOf(report.input.name)}.json`, report);
    notify({ tone: 'success', title: 'Sample report exported', message: 'The illustrative sample JSON was saved to your downloads.' });
  };

  const exportBackendReport = () => {
    if (!job.result) return;
    downloadJson(`verimodal-report-${slugOf(job.result.original_filename)}.json`, job.result);
    notify({ tone: 'success', title: 'Report exported', message: 'The analysis result was saved as JSON.' });
  };

  const deleteUploadedData = async () => {
    if (!job.videoId) return;
    setDeleting(true);
    try {
      await deleteAnalysis(job.videoId);
      notify({ tone: 'success', title: 'Data deleted', message: 'The uploaded video and its generated files were removed from the backend.' });
      job.reset();
    } catch (error) {
      notify({ tone: 'danger', title: 'Could not delete', message: error.message });
    } finally {
      setDeleting(false);
    }
  };

  const selectFromTimeline = (segment) => {
    setActiveSegmentId(segment.id);
    document.getElementById(`segment-${segment.id}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  };

  const showOnTimeline = (segment) => {
    setActiveSegmentId(segment.id);
    document.getElementById('forensic-timeline')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  };

  /* ----- progress card data (all of it from the backend) ----- */
  const progressStages = useMemo(() => {
    const uploading = job.phase === 'uploading';
    const backendStages =
      job.status?.stages ?? Object.entries(BACKEND_STAGE_LABELS).map(([id, label]) => ({ id, label, status: 'pending' }));
    return [
      {
        id: 'upload',
        label: 'Uploading video',
        status: uploading ? 'running' : 'completed',
        detail: uploading ? `${job.uploadPercent}%` : undefined,
      },
      ...backendStages,
    ];
  }, [job.phase, job.status, job.uploadPercent]);

  const progressPercent = job.phase === 'uploading' ? job.uploadPercent * 0.1 : 10 + (job.status?.progress ?? 0) * 0.9;
  const progressMessage =
    job.phase === 'uploading'
      ? `Uploading ${info.name}…`
      : job.cancelling
        ? 'Cancelling after the current step…'
        : job.status?.message ?? 'Starting analysis…';

  const samplePhase = report ? 'done' : 'idle';
  const cardPhase = upload ? job.phase : samplePhase;
  const statusText = running
    ? `Analysis running: ${progressMessage}`
    : job.phase === 'done' && job.result
      ? `Analysis complete. Assessment: ${job.result.fusion?.verdict_label ?? 'unknown'}.`
      : '';

  const visualModel = backend.health?.visual_model;
  const timelineDuration = report?.duration ?? info.duration ?? FALLBACK_DURATION;
  const showBackendReport = upload && job.phase === 'done' && job.result;
  const showSampleReport = !upload && report;
  const failed = upload && (job.phase === 'failed' || job.phase === 'cancelled');

  return (
    <>
      <PageHeader title="Video analysis">
        Upload a video to have the VeriModal backend analyse it, or open an illustrative sample report to see how results are laid out.
      </PageHeader>

      <p className="sr-only" role="status" aria-live="polite">
        {statusText}
      </p>

      {backend.status === 'offline' && (
        <Alert tone="warning" title="Backend not reachable">
          VeriModal cannot reach its analysis backend at {backend.apiBase}. Uploads need it; the illustrative samples still open. Start it with
          run_backend.bat (Windows) or <code>python app.py</code>, then{' '}
          <button type="button" className="btn btn--ghost btn--sm" onClick={backend.refresh}>
            <RotateCcw size={13} aria-hidden="true" /> check again
          </button>
          .
        </Alert>
      )}
      {backend.status === 'online' && visualModel && !visualModel.available && (
        <Alert tone="warning" title="Visual model unavailable">
          {visualModel.unavailable_reason ?? 'The Xception checkpoint could not be loaded.'} Uploaded videos will still get face detection, audio
          checks and an honest “inconclusive” assessment, but no visual score. See docs/MODEL_SETUP.md.
        </Alert>
      )}

      <div className="analysis-grid">
        <VideoInputPanel
          samples={SAMPLES}
          selectedSampleId={sampleId}
          upload={upload}
          running={running}
          backendOnline={backend.status !== 'offline'}
          onSelectSample={handleSelectSample}
          onUpload={handleUpload}
          onClearUpload={handleClearUpload}
          onRun={runAnalysis}
        />
        <SelectedVideoCard
          info={info}
          phase={cardPhase}
          report={report}
          result={job.result}
          videoRef={videoRef}
          onVideoMetadata={handleVideoMetadata}
          onVideoError={handleVideoError}
        />
      </div>

      {!upload && (
        <section className="card timeline-card" id="forensic-timeline" aria-labelledby="timeline-title">
          <header className="card__head">
            <h2 id="timeline-title" className="card__title-lg">
              Forensic timeline <span className="badge badge--warning">Illustrative sample</span>
            </h2>
            <span className="card__hint">{info.name}</span>
          </header>
          <ForensicTimeline
            duration={timelineDuration}
            segments={report?.segments ?? []}
            breakdown={report?.breakdown}
            seed={report ? `${report.input.name}:${report.profileId}` : 'idle'}
            status={samplePhase}
            runMs={0}
            activeId={activeSegmentId}
            onSelect={selectFromTimeline}
          />
        </section>
      )}

      {upload && running && (
        <AnalysisProgress
          stages={progressStages}
          percent={progressPercent}
          message={progressMessage}
          cancelling={job.cancelling}
          onCancel={job.cancel}
        />
      )}

      {failed && (
        <Alert tone={job.phase === 'failed' ? 'danger' : 'info'} title={job.phase === 'failed' ? 'Analysis failed' : 'Analysis cancelled'}>
          <p>{job.phase === 'failed' ? job.error?.message ?? 'Unable to analyse this video.' : 'No report was generated.'}</p>
          <p className="report-actions">
            <button type="button" className="btn btn--secondary btn--sm" onClick={runAnalysis}>
              <RotateCcw size={14} aria-hidden="true" /> Try again
            </button>
            <button type="button" className="btn btn--ghost btn--sm" onClick={handleClearUpload}>
              Choose another video
            </button>
          </p>
        </Alert>
      )}

      {showSampleReport && (
        <AuthenticityReport report={report} activeSegmentId={activeSegmentId} onShowOnTimeline={showOnTimeline} onExport={exportSampleReport} />
      )}

      {showBackendReport && (
        <BackendReport result={job.result} onExport={exportBackendReport} onDelete={deleteUploadedData} deleting={deleting} />
      )}

      {!running && !failed && !showSampleReport && !showBackendReport && (
        <section className="card empty-report">
          <Play size={22} aria-hidden="true" />
          <div>
            <h2>No report yet</h2>
            <p>
              {upload
                ? 'Choose Analyze video. The assessment, evidence frames and audio findings will appear here once the backend finishes.'
                : 'Upload a video to analyse it, or choose View sample report to see an illustrative example of the layout.'}
            </p>
          </div>
        </section>
      )}
    </>
  );
}
