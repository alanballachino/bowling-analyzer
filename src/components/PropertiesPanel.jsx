import React, { useState } from 'react';
import './PropertiesPanel.css';

function PropertiesPanel({
  selectedObject,
  room,
  onUpdateObject,
  onUpdateRoom,
  onDeleteObject
}) {
  const [activeTab, setActiveTab] = useState('object');

  const handleObjectChange = (property, value) => {
    if (selectedObject) {
      const numValue = property !== 'color' ? parseInt(value, 10) : value;
      if (property !== 'color' && isNaN(numValue)) return;
      onUpdateObject(selectedObject.id, { [property]: property === 'color' ? value : numValue });
    }
  };

  const handleRoomChange = (property, value) => {
    const numValue = property !== 'backgroundColor' ? parseInt(value, 10) : value;
    if (property !== 'backgroundColor' && isNaN(numValue)) return;
    onUpdateRoom({ [property]: property === 'backgroundColor' ? value : numValue });
  };

  return (
    <div className="properties-panel">
      <div className="panel-tabs">
        <button
          className={`tab-btn ${activeTab === 'object' ? 'active' : ''}`}
          onClick={() => setActiveTab('object')}
        >
          Object
        </button>
        <button
          className={`tab-btn ${activeTab === 'room' ? 'active' : ''}`}
          onClick={() => setActiveTab('room')}
        >
          Room
        </button>
      </div>

      <div className="panel-content">
        {activeTab === 'object' && (
          <div className="properties-section">
            {selectedObject ? (
              <>
                <div className="object-header">
                  <span className="object-icon">{selectedObject.icon}</span>
                  <span className="object-name">{selectedObject.name}</span>
                </div>

                <div className="property-group">
                  <label className="property-label">Position</label>
                  <div className="property-row">
                    <div className="property-field">
                      <span className="field-label">X</span>
                      <input
                        type="number"
                        value={selectedObject.x}
                        onChange={(e) => handleObjectChange('x', e.target.value)}
                        min={0}
                        max={room.width - selectedObject.width}
                      />
                    </div>
                    <div className="property-field">
                      <span className="field-label">Y</span>
                      <input
                        type="number"
                        value={selectedObject.y}
                        onChange={(e) => handleObjectChange('y', e.target.value)}
                        min={0}
                        max={room.height - selectedObject.height}
                      />
                    </div>
                  </div>
                </div>

                <div className="property-group">
                  <label className="property-label">Size</label>
                  <div className="property-row">
                    <div className="property-field">
                      <span className="field-label">W</span>
                      <input
                        type="number"
                        value={selectedObject.width}
                        onChange={(e) => handleObjectChange('width', e.target.value)}
                        min={10}
                        max={500}
                      />
                    </div>
                    <div className="property-field">
                      <span className="field-label">H</span>
                      <input
                        type="number"
                        value={selectedObject.height}
                        onChange={(e) => handleObjectChange('height', e.target.value)}
                        min={10}
                        max={500}
                      />
                    </div>
                  </div>
                </div>

                <div className="property-group">
                  <label className="property-label">Rotation</label>
                  <div className="property-row">
                    <input
                      type="range"
                      className="rotation-slider"
                      value={selectedObject.rotation}
                      onChange={(e) => handleObjectChange('rotation', e.target.value)}
                      min={0}
                      max={360}
                      step={15}
                    />
                    <span className="rotation-value">{selectedObject.rotation}°</span>
                  </div>
                </div>

                <div className="property-group">
                  <label className="property-label">Color</label>
                  <div className="property-row">
                    <input
                      type="color"
                      className="color-picker"
                      value={selectedObject.color}
                      onChange={(e) => handleObjectChange('color', e.target.value)}
                    />
                    <span className="color-value">{selectedObject.color}</span>
                  </div>
                </div>

                <div className="property-actions">
                  <button
                    className="action-btn delete"
                    onClick={() => onDeleteObject(selectedObject.id)}
                  >
                    Delete Object
                  </button>
                </div>
              </>
            ) : (
              <div className="empty-state">
                <p>Select an object to view its properties</p>
              </div>
            )}
          </div>
        )}

        {activeTab === 'room' && (
          <div className="properties-section">
            <div className="property-group">
              <label className="property-label">Room Size</label>
              <div className="property-row">
                <div className="property-field">
                  <span className="field-label">W</span>
                  <input
                    type="number"
                    value={room.width}
                    onChange={(e) => handleRoomChange('width', e.target.value)}
                    min={200}
                    max={2000}
                    step={50}
                  />
                </div>
                <div className="property-field">
                  <span className="field-label">H</span>
                  <input
                    type="number"
                    value={room.height}
                    onChange={(e) => handleRoomChange('height', e.target.value)}
                    min={200}
                    max={2000}
                    step={50}
                  />
                </div>
              </div>
            </div>

            <div className="property-group">
              <label className="property-label">Grid Size</label>
              <div className="property-row">
                <input
                  type="range"
                  className="grid-slider"
                  value={room.gridSize}
                  onChange={(e) => handleRoomChange('gridSize', e.target.value)}
                  min={10}
                  max={50}
                  step={5}
                />
                <span className="grid-value">{room.gridSize}px</span>
              </div>
            </div>

            <div className="property-group">
              <label className="property-label">Floor Color</label>
              <div className="property-row">
                <input
                  type="color"
                  className="color-picker"
                  value={room.backgroundColor}
                  onChange={(e) => handleRoomChange('backgroundColor', e.target.value)}
                />
                <span className="color-value">{room.backgroundColor}</span>
              </div>
            </div>

            <div className="preset-colors">
              <label className="property-label">Presets</label>
              <div className="color-presets">
                {['#f5f5f5', '#e8dcc8', '#d4c4a8', '#c9b896', '#a3c9a8', '#b8c9d4'].map(color => (
                  <button
                    key={color}
                    className="preset-btn"
                    style={{ backgroundColor: color }}
                    onClick={() => handleRoomChange('backgroundColor', color)}
                    title={color}
                  />
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default PropertiesPanel;
