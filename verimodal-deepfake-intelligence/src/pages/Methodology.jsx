
import PageHeader from '../components/ui/PageHeader.jsx';
import { PIPELINE } from '../data/pipeline.js';

export default function Methodology() {
  return (
    <>
      <PageHeader title="Methodology">
        Six stages turn an uploaded video into an assessment, with the evidence and the limits of each finding shown alongside it.
      </PageHeader>

      <aside className="disclaimer" aria-label="Implementation note">
        <div>
          <h2>What is and is not implemented</h2>
          <p>
            VeriModal runs on a local Flask backend: OpenCV and FFmpeg process the video, faces are scored by an Xception classifier on the CPU,
            and frames above a provisional threshold are flagged with timestamps and annotated evidence images. Localization is frame-level, not
            pixel-level.
          </p>
          <p>
            There is no trained audio deepfake detector, so audio authenticity is not assessed; audio is checked for signal quality only. The
            audio-visual check is a preliminary statistical test and never changes the assessment. Until the visual model passes a held-out
            evaluation, assessments are capped at “Suspicious” or “Inconclusive”. Scores are uncalibrated and are not proof of manipulation or
            authenticity.
          </p>
        </div>
      </aside>

      <ol className="pipeline">
        {PIPELINE.map((stage, index) => {
          const Icon = stage.icon;

          return (
            <li key={stage.id} className="pipeline__stage">
              <div className="pipeline__rail" aria-hidden="true">
                <span className="pipeline__num">{index + 1}</span>
              </div>

              <article
                className="card pipeline__card"
                aria-labelledby={`stage-${stage.id}`}
              >
                <header className="pipeline__head">
                  <span className="pipeline__icon">
                    <Icon size={20} aria-hidden="true" />
                  </span>

                  <h2 id={`stage-${stage.id}`}>
                    <span className="sr-only">
                      Stage {index + 1}:{' '}
                    </span>
                    {stage.title}
                  </h2>
                </header>

                <p className="pipeline__summary">
                  {stage.summary}
                </p>

                <ul className="pipeline__steps">
                  {stage.steps.map((step) => (
                    <li key={step}>{step}</li>
                  ))}
                </ul>

                <p className="pipeline__output">
                  <span>Produces</span> {stage.output}
                </p>
              </article>
            </li>
          );
        })}
      </ol>
    </>
  );
}
