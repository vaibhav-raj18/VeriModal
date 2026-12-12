import { Route, Routes } from 'react-router-dom';
import AppShell from './components/layout/AppShell.jsx';
import Overview from './pages/Overview.jsx';
import VideoAnalysis from './pages/VideoAnalysis.jsx';
import Benchmarks from './pages/Benchmarks.jsx';
import Methodology from './pages/Methodology.jsx';
import NotFound from './pages/NotFound.jsx';

export default function App() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route index element={<Overview />} />
        <Route path="analysis" element={<VideoAnalysis />} />
        <Route path="benchmarks" element={<Benchmarks />} />
        <Route path="methodology" element={<Methodology />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  );
}
