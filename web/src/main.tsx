// ?hold=MS keeps the page's load event back by that long (an image the
// server answers late): headless screenshots then show finished lifts.
{
  const hold = new URLSearchParams(location.search).get('hold');
  if (hold) {
    const img = document.createElement('img');
    img.src = `/api/hold?ms=${encodeURIComponent(hold)}`;
    img.style.display = 'none';
    document.body.appendChild(img);
  }
}
import { createRoot } from 'react-dom/client';
import 'dockview/dist/styles/dockview.css';
import './styles.css';
import { App } from './App';

createRoot(document.getElementById('root')!).render(<App />);
