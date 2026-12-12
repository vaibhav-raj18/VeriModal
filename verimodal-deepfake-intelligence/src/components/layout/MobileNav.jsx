import { useEffect, useRef } from 'react';
import { X } from 'lucide-react';
import SidebarContent from './SidebarContent.jsx';
import { cx } from '../../utils/format.js';

export default function MobileNav({ open, onClose, onNavigate }) {
  const closeRef = useRef(null);

  useEffect(() => {
    if (open) closeRef.current?.focus();
  }, [open]);

  return (
    <div id="mobile-nav" className={cx('drawer', open && 'is-open')} aria-hidden={!open}>
      <button
        type="button"
        className="drawer__backdrop"
        onClick={onClose}
        aria-label="Close navigation menu"
        tabIndex={open ? 0 : -1}
      />
      <div className="drawer__panel" role="dialog" aria-modal="true" aria-label="Navigation menu">
        <button ref={closeRef} type="button" className="icon-btn drawer__close" onClick={onClose} aria-label="Close navigation menu">
          <X size={20} aria-hidden="true" />
        </button>
        <SidebarContent onNavigate={onNavigate} />
      </div>
    </div>
  );
}
