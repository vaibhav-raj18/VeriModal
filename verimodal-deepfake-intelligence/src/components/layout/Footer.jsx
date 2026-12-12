import { FlaskConical } from 'lucide-react';

export default function Footer() {
  return (
    <footer className="footer">
      <FlaskConical size={18} aria-hidden="true" className="footer__icon" />
      <p>
        <strong>Research prototype.</strong> VeriModal Deepfake Intelligence is a frontend demonstration built on predefined sample data.
        It does not run a detection model, and its results must not be used for forensic, legal or editorial decisions.
      </p>
    </footer>
  );
}
