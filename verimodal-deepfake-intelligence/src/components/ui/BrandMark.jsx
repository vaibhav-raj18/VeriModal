export default function BrandMark({ size = 30 }) {
  return (
    <svg className="brand-mark" width={size} height={size} viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <rect x="1.5" y="1.5" width="29" height="29" rx="6" fill="var(--panel-raised)" stroke="var(--accent)" strokeWidth="1.5" />
      <path d="M8 10l8 13 8-13" fill="none" stroke="var(--text)" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M5 16h4M23 16h4" stroke="var(--accent)" strokeWidth="2" strokeLinecap="round" />
    </svg>
  );
}
