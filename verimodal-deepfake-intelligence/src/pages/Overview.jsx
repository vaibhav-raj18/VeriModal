import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowDown, BadgeCheck, ChevronRight, Combine, Database, Gauge, Layers, Play, Search, SearchX, X } from 'lucide-react';
import Alert from '../components/ui/Alert.jsx';
import KpiCard from '../components/ui/KpiCard.jsx';
import StatusIndicator from '../components/ui/StatusIndicator.jsx';
import { Badge, VerdictBadge } from '../components/ui/Badge.jsx';
import ForensicTimeline from '../components/analysis/ForensicTimeline.jsx';
import { MODALITIES, MODALITY_ORDER } from '../data/modalities.js';
import { SAMPLES } from '../data/samples.js';
import { DATASETS, SUMMARY } from '../data/benchmarks.js';
import { filterSamples } from '../utils/analysis.js';
import { cx } from '../utils/format.js';

const FILTERS = [
  { value: 'all', label: 'All' },
  { value: 'authentic', label: 'Authentic' },
  { value: 'manipulated', label: 'Manipulated' },
];

const HERO_SAMPLE = SAMPLES[0];

function Hero() {
  return (
    <section className="hero" aria-labelledby="hero-title">
      <div className="hero__text">
        <h1 id="hero-title">VeriModal Deepfake Intelligence</h1>
        <p className="hero__lede">
          Analyzes video frames using AI-based face classification, extracts audio features and highlights potentially suspicious moments in the video.
          </p>
        <div className="hero__actions">
          <Link to="/analysis" className="btn btn--primary btn--lg">
            <Play size={18} aria-hidden="true" />
            Analyze a video
          </Link>
          <Link to="/benchmarks" className="btn btn--secondary btn--lg">
            View benchmarks
          </Link>
        </div>

        <div className="hero__status">
          <StatusIndicator />
          
          <ul className="status-list" aria-label="System components">
            <li>
              <span className="status-dot status-dot--ok" aria-hidden="true" />
              Interface: operational
            </li>
            <li>
              <span className="status-dot status-dot--ok" aria-hidden="true" />
              Inference backend: connected
            </li>
            <li>
              <span className="status-dot status-dot--ok" aria-hidden="true" />
              Sample library: {SAMPLES.length} clips loaded
            </li>
          </ul>
        </div>
      </div>

      <figure className="hero__preview card" aria-label="Example analysis result">
        <figcaption className="hero__preview-head">
          <div>
            <p className="hero__preview-title">Example result</p>
            <p className="hero__preview-file">{HERO_SAMPLE.fileName}</p>
          </div>
          <VerdictBadge verdict={HERO_SAMPLE.verdict} />
        </figcaption>
        <ForensicTimeline
          duration={HERO_SAMPLE.metadata.duration}
          segments={HERO_SAMPLE.segments}
          breakdown={HERO_SAMPLE.breakdown}
          seed={`${HERO_SAMPLE.fileName}:${HERO_SAMPLE.id}`}
          status="done"
          compact
          still
          caption={false}
        />
        <p className="hero__preview-foot">
          {HERO_SAMPLE.segments.length} suspicious segments flagged across three signals. Open it in Video Analysis to see the details.
        </p>
      </figure>
    </section>
  );
}

function ModelComposition() {
  return (
    <section className="card composition" aria-labelledby="composition-title">
      <header className="card__head">
        <h2 id="composition-title" className="card__title-lg">
          Model composition
        </h2>
        <Link to="/methodology" className="text-link">
          Full pipeline
          <ChevronRight size={15} aria-hidden="true" />
        </Link>
      </header>
      <p className="card__lead">VeriModal processes visual and audio information through separate analysis stages to support media authenticity assessment.</p>

      <ul className="composition__streams">
        {MODALITY_ORDER.map((key) => {
          const { icon: Icon, label, blurb } = MODALITIES[key];
          return (
            <li key={key}>
              <span className="composition__icon">
                <Icon size={18} aria-hidden="true" />
              </span>
              <div>
                <strong>{label} stream</strong>
                <p>{blurb}</p>
              </div>
            </li>
          );
        })}
      </ul>

      <div className="composition__join" aria-hidden="true">
        <ArrowDown size={16} />
      </div>

      <div className="composition__fusion">
        <span className="composition__icon composition__icon--accent">
          <Combine size={18} aria-hidden="true" />
        </span>
        <div>
          <strong>Analysis and assessment</strong>
<p>Combines the available analysis outputs to present classification results, extracted features and potentially suspicious video frames.</p>
        </div>
      </div>

      <div className="composition__join" aria-hidden="true">
        <ArrowDown size={16} />
      </div>

      <ul className="composition__outputs" aria-label="Outputs">
  <li>Visual authenticity classification</li>
  <li>Frame-level suspicious region identification</li>
  <li>Audio quality and acoustic feature analysis</li>
</ul>
    </section>
  );
}

function SampleLibrary() {
  const [query, setQuery] = useState('');
  const [verdict, setVerdict] = useState('all');
  const results = useMemo(() => filterSamples(SAMPLES, query, verdict), [query, verdict]);
  const filtered = query.trim() !== '' || verdict !== 'all';

  const clearAll = () => {
    setQuery('');
    setVerdict('all');
  };

  return (
    <section className="card library" aria-labelledby="library-title">
      <header className="card__head">
        <h2 id="library-title" className="card__title-lg">
          Sample analysis library
        </h2>
        <span className="card__hint" aria-live="polite">
          {results.length} of {SAMPLES.length} clips
        </span>
      </header>

      <div className="library__controls">
        <div className="search-field">
          <Search size={17} aria-hidden="true" />
          <label htmlFor="library-search" className="sr-only">
            Search sample clips
          </label>
          <input
            id="library-search"
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search by name, file, dataset or verdict"
            autoComplete="off"
          />
          {query && (
            <button type="button" className="icon-btn icon-btn--sm" onClick={() => setQuery('')} aria-label="Clear search">
              <X size={15} aria-hidden="true" />
            </button>
          )}
        </div>

        <div className="segmented" role="group" aria-label="Filter by verdict">
          {FILTERS.map((filter) => (
            <button
              key={filter.value}
              type="button"
              className={cx('segmented__item', verdict === filter.value && 'is-active')}
              aria-pressed={verdict === filter.value}
              onClick={() => setVerdict(filter.value)}
            >
              {filter.label}
            </button>
          ))}
        </div>
      </div>

      {results.length === 0 ? (
        <div className="empty-state">
          <SearchX size={28} aria-hidden="true" />
          <h3>No clips match</h3>
          <p>
            {query.trim() ? `Nothing in the library matches “${query.trim()}”.` : 'No clips have that verdict.'} Try a different word, or show every clip.
          </p>
          {filtered && (
            <button type="button" className="btn btn--secondary btn--sm" onClick={clearAll}>
              Show all clips
            </button>
          )}
        </div>
      ) : (
        <ul className="library__list">
          {results.map((sample) => (
            <li key={sample.id}>
              <Link to={`/analysis?sample=${sample.id}`} className="library-row" aria-label={`Open ${sample.title} in Video Analysis`}>
                <div className="library-row__main">
                  <strong>{sample.title}</strong>
                  <span>{sample.fileName}</span>
                  <p>{sample.description}</p>
                </div>
                <div className="library-row__side">
                  <Badge tone="neutral">{sample.source}</Badge>
                  <VerdictBadge verdict={sample.verdict} />
                  <span className="library-row__score">
                    {sample.overallScore.toFixed(1)}
                    <small>/100</small>
                  </span>
                </div>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

export default function Overview() {
  return (
    <>
      <Hero />

      

      <section className="kpi-grid" aria-label="Key figures">
        <KpiCard icon={Gauge} label="Best benchmark AUC" value={SUMMARY.bestAuc.toFixed(3)} caption={`On ${SUMMARY.bestDataset}`} />
        <KpiCard icon={BadgeCheck} label="Benchmark accuracy" value={`${SUMMARY.accuracy.toFixed(1)}%`} caption="Full multimodal model" />
        <KpiCard icon={Layers} label="Modalities analyzed" value={SUMMARY.modalities} caption="Visual, audio and lip-sync" />
        <KpiCard icon={Database} label="Evaluation datasets" value={SUMMARY.datasets} caption={DATASETS.map((d) => d.name).join(', ')} />
      </section>

      <div className="overview-grid">
        <ModelComposition />
        <SampleLibrary />
      </div>
    </>
  );
}
