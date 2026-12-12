import { Link, useLocation } from 'react-router-dom';
import { ChevronRight } from 'lucide-react';
import { getRouteMeta } from '../../data/navigation.js';

export default function Breadcrumbs() {
  const { pathname } = useLocation();
  const current = getRouteMeta(pathname);

  return (
    <nav className="breadcrumbs" aria-label="Breadcrumb">
      <ol>
        <li>
          <Link to="/">VeriModal</Link>
        </li>
        <li aria-hidden="true" className="breadcrumbs__sep">
          <ChevronRight size={14} />
        </li>
        <li aria-current="page">{current.label}</li>
      </ol>
    </nav>
  );
}
