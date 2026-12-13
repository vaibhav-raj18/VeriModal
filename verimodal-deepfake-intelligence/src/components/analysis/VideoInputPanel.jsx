import { useRef, useState } from 'react';
import { FileVideo, Play, Upload, X } from 'lucide-react';
import Spinner from '../ui/Spinner.jsx';
import { cx, formatBytes, formatClock } from '../../utils/format.js';

export default function VideoInputPanel({
  samples,
  selectedSampleId,
  upload,
  running,
  backendOnline = true,
  onSelectSample,
  onUpload,
  onClearUpload,
  onRun,
}) {
  const fileInput = useRef(null);
  const [dragging, setDragging] = useState(false);

  const handleDrop = (event) => {
    event.preventDefault();
    setDragging(false);
    if (running) return;
    const file = event.dataTransfer.files?.[0];
    if (file) onUpload(file);
  };

  return (
    <section className="card input-panel" aria-labelledby="input-title">
      <header className="card__head">
        <h2 id="input-title" className="card__title-lg">
          Video input
        </h2>
      </header>

      <div className="input-panel__block">
        <h3 className="label">Upload a video</h3>
        <input
          ref={fileInput}
          id="video-file"
          className="sr-only"
          type="file"
          accept="video/*"
          disabled={running}
          onChange={(event) => {
            const file = event.target.files?.[0];
            event.target.value = ''; // lets the same file be picked again later
            if (file) onUpload(file);
          }}
        />
        <button
          type="button"
          className={cx('dropzone', dragging && 'is-dragging')}
          disabled={running}
          onClick={() => fileInput.current?.click()}
          onDragOver={(event) => {
            event.preventDefault();
            if (!running) setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
        >
          <Upload size={20} aria-hidden="true" />
          <span className="dropzone__title">Choose a video file</span>
          <span className="dropzone__hint">or drop one here. It is sent to the VeriModal backend you are running, not to a third party.</span>
        </button>

        {upload && (
          <div className="file-chip" data-testid="selected-file">
            <FileVideo size={18} aria-hidden="true" />
            <div className="file-chip__text">
              <strong title={upload.file.name}>{upload.file.name}</strong>
              <span>
                {formatBytes(upload.file.size)}
                {Number.isFinite(upload.meta?.duration) ? `, ${formatClock(upload.meta.duration)}` : ''}
              </span>
            </div>
            <button type="button" className="icon-btn icon-btn--sm" onClick={onClearUpload} disabled={running} aria-label="Remove uploaded file">
              <X size={16} aria-hidden="true" />
            </button>
          </div>
        )}
      </div>

      <fieldset className="input-panel__block sample-picker" disabled={running}>
        <legend className="label">Or open an illustrative sample report</legend>
        <p className="sample-picker__note">Fixed, fictional demo data. Nothing is analysed and no model runs.</p>
        <div className="sample-picker__list">
          {samples.map((sample) => {
            const checked = !upload && sample.id === selectedSampleId;
            return (
              <label key={sample.id} className="sample-option">
                <input
                  type="radio"
                  name="sample-video"
                  value={sample.id}
                  checked={checked}
                  onChange={() => onSelectSample(sample.id)}
                />
                <span className="sample-option__body">
                  <span className="sample-option__title">{sample.title}</span>
                  <span className="sample-option__file">{sample.fileName}</span>
                  <span className="sample-option__meta">
                    {sample.source}, {formatClock(sample.metadata.duration)}
                  </span>
                </span>
              </label>
            );
          })}
        </div>
      </fieldset>

      <button
        type="button"
        className="btn btn--primary btn--lg btn--block"
        onClick={onRun}
        disabled={running || (Boolean(upload) && !backendOnline)}
      >
        {running ? <Spinner size={18} /> : <Play size={18} aria-hidden="true" />}
        {running ? 'Analyzing…' : upload ? 'Analyze video' : 'View sample report'}
      </button>
      {upload && !backendOnline && (
        <p className="sample-picker__note" role="status">
          The backend is offline, so this video cannot be analysed yet.
        </p>
      )}
    </section>
  );
}
