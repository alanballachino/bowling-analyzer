import React, { useState, useCallback } from 'react';
import Toolbar from './components/Toolbar';
import ObjectLibrary from './components/ObjectLibrary';
import Canvas from './components/Canvas';
import PropertiesPanel from './components/PropertiesPanel';
import './App.css';

const initialRoom = {
  width: 800,
  height: 500,
  gridSize: 20,
  backgroundColor: '#f5f5f5'
};

function App() {
  const [room, setRoom] = useState(initialRoom);
  const [objects, setObjects] = useState([]);
  const [selectedObjectId, setSelectedObjectId] = useState(null);
  const [tool, setTool] = useState('select'); // select, wall, delete
  const [zoom, setZoom] = useState(1);
  const [showGrid, setShowGrid] = useState(true);

  const selectedObject = objects.find(obj => obj.id === selectedObjectId);

  const handleAddObject = useCallback((objectType) => {
    const newObject = {
      id: Date.now(),
      type: objectType.type,
      name: objectType.name,
      x: room.width / 2 - objectType.width / 2,
      y: room.height / 2 - objectType.height / 2,
      width: objectType.width,
      height: objectType.height,
      rotation: 0,
      color: objectType.color,
      icon: objectType.icon
    };
    setObjects(prev => [...prev, newObject]);
    setSelectedObjectId(newObject.id);
    setTool('select');
  }, [room.width, room.height]);

  const handleUpdateObject = useCallback((id, updates) => {
    setObjects(prev => prev.map(obj =>
      obj.id === id ? { ...obj, ...updates } : obj
    ));
  }, []);

  const handleDeleteObject = useCallback((id) => {
    setObjects(prev => prev.filter(obj => obj.id !== id));
    if (selectedObjectId === id) {
      setSelectedObjectId(null);
    }
  }, [selectedObjectId]);

  const handleSelectObject = useCallback((id) => {
    setSelectedObjectId(id);
    if (tool === 'delete' && id) {
      handleDeleteObject(id);
    }
  }, [tool, handleDeleteObject]);

  const handleClearCanvas = useCallback(() => {
    setObjects([]);
    setSelectedObjectId(null);
  }, []);

  const handleZoomIn = useCallback(() => {
    setZoom(prev => Math.min(prev + 0.1, 2));
  }, []);

  const handleZoomOut = useCallback(() => {
    setZoom(prev => Math.max(prev - 0.1, 0.5));
  }, []);

  const handleResetZoom = useCallback(() => {
    setZoom(1);
  }, []);

  const handleUpdateRoom = useCallback((updates) => {
    setRoom(prev => ({ ...prev, ...updates }));
  }, []);

  return (
    <div className="app-container landscape">
      {/* Left: Object Library */}
      <aside className="sidebar left-sidebar">
        <ObjectLibrary onAddObject={handleAddObject} />
      </aside>

      {/* Center: Main Canvas Area */}
      <main className="main-area">
        <Toolbar
          tool={tool}
          setTool={setTool}
          zoom={zoom}
          onZoomIn={handleZoomIn}
          onZoomOut={handleZoomOut}
          onResetZoom={handleResetZoom}
          showGrid={showGrid}
          setShowGrid={setShowGrid}
          onClear={handleClearCanvas}
        />
        <div className="canvas-wrapper">
          <Canvas
            room={room}
            objects={objects}
            selectedObjectId={selectedObjectId}
            onSelectObject={handleSelectObject}
            onUpdateObject={handleUpdateObject}
            tool={tool}
            zoom={zoom}
            showGrid={showGrid}
          />
        </div>
        <div className="status-bar">
          <span>Room: {room.width} x {room.height} px</span>
          <span>Objects: {objects.length}</span>
          <span>Zoom: {Math.round(zoom * 100)}%</span>
        </div>
      </main>

      {/* Right: Properties Panel */}
      <aside className="sidebar right-sidebar">
        <PropertiesPanel
          selectedObject={selectedObject}
          room={room}
          onUpdateObject={handleUpdateObject}
          onUpdateRoom={handleUpdateRoom}
          onDeleteObject={handleDeleteObject}
        />
      </aside>
    </div>
  );
}

export default App;
