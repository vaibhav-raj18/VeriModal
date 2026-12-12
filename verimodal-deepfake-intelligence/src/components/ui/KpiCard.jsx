export default function KpiCard({ icon: Icon, label, value, caption }) {
  return (
    <div className="kpi">
      <div className="kpi__top">
        <span className="kpi__label">{label}</span>
        {Icon && <Icon size={17} aria-hidden="true" />}
      </div>
      <p className="kpi__value">{value}</p>
      <p className="kpi__caption">{caption}</p>
    </div>
  );
}
