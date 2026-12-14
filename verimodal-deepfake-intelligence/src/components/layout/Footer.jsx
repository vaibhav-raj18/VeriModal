import { FlaskConical } from 'lucide-react';

export default function Footer() {
  return (
    <footer className="footer">
      <FlaskConical size={18} aria-hidden="true" className="footer__icon" />
      <p>
        <strong>Research prototype.</strong> VeriModal Deepfake Intelligence analyses uploaded videos on a locally running backend with an
        experimental face classifier. Its scores are uncalibrated and have not been validated on a held-out dataset in this project, so
        results must not be used for forensic, legal or editorial decisions.
      </p>
    </footer>
  );
}
