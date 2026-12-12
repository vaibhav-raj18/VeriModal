const MAX_KHZ = 10;
const KHZ_TICKS = [0, 2, 4, 6, 8, 10];

/** Where in the frame the anomaly sits (percent box over a stylised face). */
export function RegionMap({ region }) {
  const { x, y, w, h } = region.box;
  const description = `${region.label}. Horizontal ${x} to ${x + w} percent, vertical ${y} to ${y + h} percent of the frame.`;
  return (
    <figure className="region-map">
      <div className="region-map__frame" role="img" aria-label={description}>
        <span className="region-map__face" />
        <span className="region-map__box" style={{ left: `${x}%`, top: `${y}%`, width: `${w}%`, height: `${h}%` }} />
      </div>
      <figcaption>
        x {x}–{x + w}%, y {y}–{y + h}%
      </figcaption>
    </figure>
  );
}

/** Which band of the audio spectrum is affected (0-10 kHz scale). */
export function BandMap({ band }) {
  if (!band) {
    return (
      <figure className="band-map band-map--na">
        <p>No audio band flagged. This finding is visual only.</p>
      </figure>
    );
  }
  const left = (band.low / MAX_KHZ) * 100;
  const width = ((band.high - band.low) / MAX_KHZ) * 100;
  return (
    <figure className="band-map">
      <div className="band-map__scale" role="img" aria-label={`Affected audio band ${band.low} to ${band.high} kilohertz`}>
        <span className="band-map__band" style={{ left: `${left}%`, width: `${width}%` }} />
      </div>
      <div className="band-map__ticks" aria-hidden="true">
        {KHZ_TICKS.map((khz) => (
          <span key={khz} style={{ left: `${(khz / MAX_KHZ) * 100}%` }}>
            {khz}
          </span>
        ))}
      </div>
      <figcaption>
        {band.low}–{band.high} kHz
      </figcaption>
    </figure>
  );
}
