import { Loader2 } from 'lucide-react';

export default function Spinner({ size = 18 }) {
  return <Loader2 className="spin" size={size} aria-hidden="true" />;
}
