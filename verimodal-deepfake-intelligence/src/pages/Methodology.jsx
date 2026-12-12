
import PageHeader from '../components/ui/PageHeader.jsx';
import { PIPELINE } from '../data/pipeline.js';

export default function Methodology() {
  return (
    <>
      <PageHeader title="Methodology">
        Four stages examine video content and identify potentially suspicious
        moments using the implemented analysis pipeline.
      </PageHeader>

      <aside className="disclaimer" aria-label="Implementation note">
        <div>
          <h2>Current implementation</h2>
          <p>
            VeriModal uses an integrated Flask backend with OpenCV-based
            video processing, face detection and Xception-based deepfake
            classification. Audio features are extracted separately.
            Frame-level results identify potentially suspicious frames.
          </p>
          <p>
            Audio-video synchronization and multimodal fusion are not yet
            implemented. Model scores are indicative and should not be
            treated as definitive proof of manipulation.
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
