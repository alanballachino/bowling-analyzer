import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import './index.css';

// Lock to landscape if possible
if (screen.orientation && screen.orientation.lock) {
  screen.orientation.lock('landscape').catch(() => {
    // Orientation lock not supported or denied
  });
}

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
