import { Link, NavLink } from 'react-router-dom';
import BrandMark from '../ui/BrandMark.jsx';
import { NAV_ITEMS } from '../../data/navigation.js';
import { cx } from '../../utils/format.js';

/** Shared by the fixed desktop sidebar and the mobile drawer. */
export default function SidebarContent({ onNavigate }) {

  return (
    <div className="sidebar__inner">
      <Link to="/" className="brand" onClick={onNavigate} aria-label="VeriModal Deepfake Intelligence, overview">
        <BrandMark />
        <span className="brand__text">
          <strong>VeriModal</strong>
          <span>Deepfake Intelligence</span>
        </span>
      </Link>

      <nav className="sidebar__nav" aria-label="Primary">
        <ul>
          {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
            <li key={to}>
              <NavLink to={to} end={end} onClick={onNavigate} className={({ isActive }) => cx('nav-link', isActive && 'is-active')}>
                <Icon size={18} aria-hidden="true" />
                <span>{label}</span>
              </NavLink>
            </li>
          ))}
        </ul>
      </nav>

      <div className="sidebar__footer">
        <p className="sidebar__version">Prototype build 0.1</p>
      </div>
    </div>
  );
}
