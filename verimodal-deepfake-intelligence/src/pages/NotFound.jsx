import { Link } from 'react-router-dom';
import { SearchX } from 'lucide-react';

export default function NotFound() {
  return (
    <section className="card empty-state empty-state--page">
      <SearchX size={32} aria-hidden="true" />
      <h1>That page does not exist</h1>
      <p>The address may be mistyped, or the page may have moved. Head back to the overview to find your way.</p>
      <Link to="/" className="btn btn--primary">
        Go to overview
      </Link>
    </section>
  );
}
