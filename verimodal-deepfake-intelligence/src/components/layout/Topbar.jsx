
import { forwardRef } from 'react';
import { Link } from 'react-router-dom';
import { Menu } from 'lucide-react';
import BrandMark from '../ui/BrandMark.jsx';
import StatusIndicator from '../ui/StatusIndicator.jsx';
import { Badge } from '../ui/Badge.jsx';

const Topbar = forwardRef(function Topbar({ navOpen, onMenu }, menuRef) {
  return (
    <header className="topbar">
      <button
        ref={menuRef}
        type="button"
        className="icon-btn topbar__menu"
        onClick={onMenu}
        aria-label="Open navigation menu"
        aria-expanded={navOpen}
        aria-controls="mobile-nav"
      >
        <Menu size={22} aria-hidden="true" />
      </button>

      <Link to="/" className="topbar__brand" aria-label="VeriModal, overview">
        <BrandMark size={26} />
        <span>VeriModal</span>
      </Link>

      <div className="topbar__spacer" />

      <StatusIndicator compact />

      
    </header>
  );
});

export default Topbar;
