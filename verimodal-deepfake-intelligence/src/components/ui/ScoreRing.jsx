import { useEffect, useState } from 'react';

const RADIUS = 52;
const CIRCUMFERENCE = 2 * Math.PI * RADIUS;

/** Circular readout for the overall 0-100 authenticity score. */
export default function ScoreRing({ score, tone }) {
  const [shown, setShown] = useState(0);
  useEffect(() => {
    const id = setTimeout(() => setShown(score), 80);
    return () => clearTimeout(id);
  }, [score]);

  return (
    <div className="score-ring" role="img" aria-label={`Overall authenticity score ${score.toFixed(1)} out of 100`}>
      <svg viewBox="0 0 120 120" aria-hidden="true">
        <circle className="score-ring__track" cx="60" cy="60" r={RADIUS} />
        <circle
          className={`score-ring__arc score-ring__arc--${tone}`}
          cx="60"
          cy="60"
          r={RADIUS}
          strokeDasharray={CIRCUMFERENCE}
          strokeDashoffset={CIRCUMFERENCE * (1 - shown / 100)}
          transform="rotate(-90 60 60)"
        />
      </svg>
      <div className="score-ring__label">
        <strong>{score.toFixed(1)}</strong>
        <span>out of 100</span>
      </div>
    </div>
  );
}
