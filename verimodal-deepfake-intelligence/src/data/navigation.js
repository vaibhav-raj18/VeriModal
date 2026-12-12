import { LayoutDashboard, Video, BarChart3, Workflow } from 'lucide-react';

export const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutDashboard, end: true },
  { to: '/analysis', label: 'Video Analysis', icon: Video },
  { to: '/benchmarks', label: 'Research Benchmarks', icon: BarChart3 },
  { to: '/methodology', label: 'Methodology', icon: Workflow },
];

/** Resolve the nav entry for a pathname (used by breadcrumbs and the document title). */
export function getRouteMeta(pathname) {
  const clean = pathname.replace(/\/+$/, '') || '/';
  const match = NAV_ITEMS.find((item) => (item.end ? item.to === clean : clean === item.to || clean.startsWith(`${item.to}/`)));
  return match ?? { to: clean, label: 'Page not found', icon: null };
}
