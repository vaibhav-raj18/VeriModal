import { useEffect, useRef, useState } from 'react';
import { Outlet, useLocation } from 'react-router-dom';
import SidebarContent from './SidebarContent.jsx';
import MobileNav from './MobileNav.jsx';
import Topbar from './Topbar.jsx';
import Breadcrumbs from './Breadcrumbs.jsx';
import Footer from './Footer.jsx';
import { getRouteMeta } from '../../data/navigation.js';

export default function AppShell() {
  const [navOpen, setNavOpen] = useState(false);
  const menuButtonRef = useRef(null);
  const { pathname } = useLocation();

  // New page: close the drawer, return to the top, update the tab title.
  useEffect(() => {
    setNavOpen(false);
    window.scrollTo(0, 0);
    document.title = `${getRouteMeta(pathname).label} | VeriModal Deepfake Intelligence`;
  }, [pathname]);

  // While the drawer is open: Escape closes it and the page behind it does not scroll.
  useEffect(() => {
    if (!navOpen) return undefined;
    const onKeyDown = (event) => {
      if (event.key === 'Escape') {
        setNavOpen(false);
        menuButtonRef.current?.focus();
      }
    };
    document.addEventListener('keydown', onKeyDown);
    document.body.style.overflow = 'hidden';
    return () => {
      document.removeEventListener('keydown', onKeyDown);
      document.body.style.overflow = '';
    };
  }, [navOpen]);

  // Widening the window past the mobile breakpoint closes the drawer.
  useEffect(() => {
    if (!window.matchMedia) return undefined;
    const query = window.matchMedia('(min-width: 1024px)');
    const onChange = (event) => {
      if (event.matches) setNavOpen(false);
    };
    query.addEventListener('change', onChange);
    return () => query.removeEventListener('change', onChange);
  }, []);

  const closeNav = () => setNavOpen(false);

  return (
    <div className="shell">
      <a className="skip-link" href="#main">
        Skip to main content
      </a>

      <aside className="sidebar" aria-label="Sidebar">
        <SidebarContent />
      </aside>
      <MobileNav
        open={navOpen}
        onNavigate={closeNav}
        onClose={() => {
          closeNav();
          menuButtonRef.current?.focus();
        }}
      />

      <div className="shell__content">
        <Topbar ref={menuButtonRef} navOpen={navOpen} onMenu={() => setNavOpen(true)} />
        <main id="main" className="main" tabIndex={-1}>
          <Breadcrumbs />
          <Outlet />
        </main>
        <Footer />
      </div>
    </div>
  );
}
