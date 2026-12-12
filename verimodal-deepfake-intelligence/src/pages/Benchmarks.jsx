import { useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, ArrowUpDown } from 'lucide-react';
import PageHeader from '../components/ui/PageHeader.jsx';
import Alert from '../components/ui/Alert.jsx';
import { MODALITIES } from '../data/modalities.js';
import { ABLATION, DATASETS, METRICS, SUMMARY } from '../data/benchmarks.js';
import { cx } from '../utils/format.js';

const COLUMNS = [
  { key: 'auc', format: (v) => v.toFixed(3), better: 'higher', bar: true },
  { key: 'accuracy', format: (v) => `${v.toFixed(1)}%`, better: 'higher' },
  { key: 'pauc', format: (v) => v.toFixed(3), better: 'higher' },
  { key: 'eer', format: (v) => `${v.toFixed(1)}%`, better: 'lower' },
  { key: 'ap50', format: (v) => v.toFixed(3), better: 'higher' },
];

const metricByKey = Object.fromEntries(METRICS.map((m) => [m.key, m]));

/** Position of a value between chance level and perfect, as a percentage. */
const aboveChance = (value, chance, max) => ((value - chance) / (max - chance)) * 100;

function bestValue(column) {
  const values = DATASETS.map((d) => d[column.key]);
  return column.better === 'lower' ? Math.min(...values) : Math.max(...values);
}

function DatasetTable() {
  const [sort, setSort] = useState({ key: null, dir: 'desc' });

  const rows = useMemo(() => {
    if (!sort.key) return DATASETS;
    const column = COLUMNS.find((c) => c.key === sort.key);
    const factor = sort.dir === 'asc' ? 1 : -1;
    return [...DATASETS].sort((a, b) => (a[column.key] - b[column.key]) * factor);
  }, [sort]);

  const toggle = (key) =>
    setSort((current) => {
      if (current.key !== key) return { key, dir: key === 'eer' ? 'asc' : 'desc' };
      return { key, dir: current.dir === 'asc' ? 'desc' : 'asc' };
    });

  const best = Object.fromEntries(COLUMNS.map((c) => [c.key, bestValue(c)]));

  return (
    <section className="card" aria-labelledby="datasets-title">
      <header className="card__head">
        <h2 id="datasets-title" className="card__title-lg">
          Dataset performance
        </h2>
        <span className="card__hint">Select a column heading to sort</span>
      </header>

      <div className="table-wrap" tabIndex={0} role="region" aria-labelledby="datasets-title">
        <table className="data-table">
          <thead>
            <tr>
              <th scope="col" className="data-table__name">
                Dataset
              </th>
              {COLUMNS.map((column) => {
                const metric = metricByKey[column.key];
                const active = sort.key === column.key;
                const Icon = !active ? ArrowUpDown : sort.dir === 'asc' ? ArrowUp : ArrowDown;
                return (
                  <th key={column.key} scope="col" aria-sort={active ? (sort.dir === 'asc' ? 'ascending' : 'descending') : 'none'}>
                    <button type="button" className={cx('sort-btn', active && 'is-active')} onClick={() => toggle(column.key)} title={metric.name}>
                      {metric.label}
                      <Icon size={13} aria-hidden="true" />
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {rows.map((dataset) => (
              <tr key={dataset.id}>
                <th scope="row" className="data-table__name">
                  {dataset.name}
                </th>
                {COLUMNS.map((column) => {
                  const value = dataset[column.key];
                  return (
                    <td key={column.key} className={cx(value === best[column.key] && 'is-best')}>
                      <span className="data-table__num">{column.format(value)}</span>
                      {column.bar && (
                        <span className="auc-bar" aria-hidden="true">
                          <span style={{ width: `${aboveChance(value, 0.5, 1)}%` }} />
                        </span>
                      )}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p className="card__foot">
        The best result in each column is highlighted. AUC bars start at 0.5, the level of random guessing. AUC and accuracy are the
        project’s reported figures; pAUC, EER and AP@50 are illustrative placeholders until real results are added.
      </p>
    </section>
  );
}

function MetricDefinitions() {
  return (
    <section className="card" aria-labelledby="metrics-title">
      <header className="card__head">
        <h2 id="metrics-title" className="card__title-lg">
          What the metrics mean
        </h2>
      </header>
      <dl className="definitions">
        {METRICS.map((metric) => (
          <div key={metric.key}>
            <dt>
              {metric.label}
              <span>{metric.name}</span>
            </dt>
            <dd>
              {metric.definition} <em>{metric.better === 'higher' ? 'Higher is better.' : 'Lower is better.'}</em>
            </dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

function AblationStudy() {
  const baseline = ABLATION[0];
  const gain = SUMMARY.fullGainOverBestPair;

  return (
    <section className="card" aria-labelledby="ablation-title">
      <header className="card__head">
        <h2 id="ablation-title" className="card__title-lg">
          Modality ablation study
        </h2>
        <span className="card__hint">Same model, different inputs</span>
      </header>
      <p className="card__lead">
        Removing a modality shows how much each one contributes. Gains are measured against the {baseline.label} baseline.
      </p>

      <ul className="ablation">
        {ABLATION.map((row) => {
          const dAuc = row.auc - baseline.auc;
          const dAcc = row.accuracy - baseline.accuracy;
          return (
            <li key={row.id} className={cx('ablation__row', row.full && 'is-full')}>
              <div className="ablation__name">
                <strong>{row.label}</strong>
                <span className="ablation__icons" aria-label={`Uses ${row.modalities.map((m) => MODALITIES[m].label).join(', ')}`}>
                  {row.modalities.map((key) => {
                    const Icon = MODALITIES[key].icon;
                    return <Icon key={key} size={15} aria-hidden="true" />;
                  })}
                </span>
              </div>

              <div className="ablation__metric">
                <div className="ablation__metric-head">
                  <span>AUC</span>
                  <strong>{row.auc.toFixed(3)}</strong>
                </div>
                <div className="ablation__bar" aria-hidden="true">
                  <span style={{ width: `${aboveChance(row.auc, 0.5, 1)}%` }} />
                </div>
              </div>

              <div className="ablation__metric">
                <div className="ablation__metric-head">
                  <span>Accuracy</span>
                  <strong>{row.accuracy.toFixed(1)}%</strong>
                </div>
                <div className="ablation__bar" aria-hidden="true">
                  <span style={{ width: `${aboveChance(row.accuracy, 50, 100)}%` }} />
                </div>
              </div>

              <p className="ablation__gain">
                {row === baseline ? (
                  'Baseline'
                ) : (
                  <>
                    <strong>+{dAuc.toFixed(3)}</strong> AUC
                    <br />
                    <strong>+{dAcc.toFixed(1)}</strong> pts accuracy
                  </>
                )}
              </p>
            </li>
          );
        })}
      </ul>

      <Alert tone="success" className="ablation__summary">
        Adding the third modality to the strongest pair ({gain.pair}) lifts AUC by {gain.auc.toFixed(3)} and accuracy by{' '}
        {gain.accuracy.toFixed(1)} points. Bars start at chance level (AUC 0.5, accuracy 50%).
      </Alert>
    </section>
  );
}

export default function Benchmarks() {
  return (
    <>
      <PageHeader title="Research benchmarks">
        How the detector performs on four public deepfake datasets, and how much each signal adds.
      </PageHeader>
      <div className="stack">
        <DatasetTable />
        <MetricDefinitions />
        <AblationStudy />
      </div>
    </>
  );
}
