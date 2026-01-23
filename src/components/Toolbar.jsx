import React from 'react';
import './Toolbar.css';

function Toolbar({
  tool,
  setTool,
  zoom,
  onZoomIn,
  onZoomOut,
  onResetZoom,
  showGrid,
  setShowGrid,
  onClear
}) {
  return (
    <div className="toolbar">
      <div className="toolbar-section tools">
        <button
          className={`toolbar-btn ${tool === 'select' ? 'active' : ''}`}
          onClick={() => setTool('select')}
          title="Select & Move (V)"
        >
          <span className="btn-icon">↖</span>
          <span className="btn-label">Select</span>
        </button>
        <button
          className={`toolbar-btn ${tool === 'delete' ? 'active' : ''}`}
          onClick={() => setTool('delete')}
          title="Delete Object (D)"
        >
          <span className="btn-icon">🗑️</span>
          <span className="btn-label">Delete</span>
        </button>
      </div>

      <div className="toolbar-divider" />

      <div className="toolbar-section zoom">
        <button
          className="toolbar-btn"
          onClick={onZoomOut}
          title="Zoom Out (-)"
          disabled={zoom <= 0.5}
        >
          <span className="btn-icon">−</span>
        </button>
        <button
          className="toolbar-btn zoom-level"
          onClick={onResetZoom}
          title="Reset Zoom (0)"
        >
          {Math.round(zoom * 100)}%
        </button>
        <button
          className="toolbar-btn"
          onClick={onZoomIn}
          title="Zoom In (+)"
          disabled={zoom >= 2}
        >
          <span className="btn-icon">+</span>
        </button>
      </div>

      <div className="toolbar-divider" />

      <div className="toolbar-section view">
        <button
          className={`toolbar-btn ${showGrid ? 'active' : ''}`}
          onClick={() => setShowGrid(!showGrid)}
          title="Toggle Grid (G)"
        >
          <span className="btn-icon">▦</span>
          <span className="btn-label">Grid</span>
        </button>
      </div>

      <div className="toolbar-spacer" />

      <div className="toolbar-section actions">
        <button
          className="toolbar-btn danger"
          onClick={onClear}
          title="Clear All Objects"
        >
          <span className="btn-icon">✕</span>
          <span className="btn-label">Clear</span>
        </button>
      </div>
    </div>
  );
}

export default Toolbar;
