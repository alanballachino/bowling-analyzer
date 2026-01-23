import React, { useRef, useState, useCallback, useEffect } from 'react';
import './Canvas.css';

function Canvas({
  room,
  objects,
  selectedObjectId,
  onSelectObject,
  onUpdateObject,
  tool,
  zoom,
  showGrid
}) {
  const canvasRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  const [dragObjectStart, setDragObjectStart] = useState({ x: 0, y: 0 });

  const getMousePos = useCallback((e) => {
    const rect = canvasRef.current.getBoundingClientRect();
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const clientY = e.touches ? e.touches[0].clientY : e.clientY;
    return {
      x: (clientX - rect.left) / zoom,
      y: (clientY - rect.top) / zoom
    };
  }, [zoom]);

  const handleMouseDown = useCallback((e, objectId = null) => {
    e.stopPropagation();
    const pos = getMousePos(e);

    if (tool === 'select' && objectId) {
      onSelectObject(objectId);
      const obj = objects.find(o => o.id === objectId);
      if (obj) {
        setIsDragging(true);
        setDragStart(pos);
        setDragObjectStart({ x: obj.x, y: obj.y });
      }
    } else if (tool === 'delete' && objectId) {
      onSelectObject(objectId);
    } else if (!objectId) {
      onSelectObject(null);
    }
  }, [tool, objects, onSelectObject, getMousePos]);

  const handleMouseMove = useCallback((e) => {
    if (!isDragging || !selectedObjectId) return;

    const pos = getMousePos(e);
    const dx = pos.x - dragStart.x;
    const dy = pos.y - dragStart.y;

    let newX = dragObjectStart.x + dx;
    let newY = dragObjectStart.y + dy;

    // Snap to grid
    if (showGrid) {
      newX = Math.round(newX / room.gridSize) * room.gridSize;
      newY = Math.round(newY / room.gridSize) * room.gridSize;
    }

    // Keep within bounds
    const obj = objects.find(o => o.id === selectedObjectId);
    if (obj) {
      newX = Math.max(0, Math.min(newX, room.width - obj.width));
      newY = Math.max(0, Math.min(newY, room.height - obj.height));
    }

    onUpdateObject(selectedObjectId, { x: newX, y: newY });
  }, [isDragging, selectedObjectId, dragStart, dragObjectStart, room, showGrid, objects, onUpdateObject, getMousePos]);

  const handleMouseUp = useCallback(() => {
    setIsDragging(false);
  }, []);

  useEffect(() => {
    window.addEventListener('mouseup', handleMouseUp);
    window.addEventListener('touchend', handleMouseUp);
    return () => {
      window.removeEventListener('mouseup', handleMouseUp);
      window.removeEventListener('touchend', handleMouseUp);
    };
  }, [handleMouseUp]);

  const renderGrid = () => {
    if (!showGrid) return null;

    const lines = [];
    const gridColor = 'rgba(100, 100, 150, 0.2)';

    // Vertical lines
    for (let x = 0; x <= room.width; x += room.gridSize) {
      lines.push(
        <line
          key={`v-${x}`}
          x1={x}
          y1={0}
          x2={x}
          y2={room.height}
          stroke={gridColor}
          strokeWidth={x % (room.gridSize * 5) === 0 ? 0.5 : 0.25}
        />
      );
    }

    // Horizontal lines
    for (let y = 0; y <= room.height; y += room.gridSize) {
      lines.push(
        <line
          key={`h-${y}`}
          x1={0}
          y1={y}
          x2={room.width}
          y2={y}
          stroke={gridColor}
          strokeWidth={y % (room.gridSize * 5) === 0 ? 0.5 : 0.25}
        />
      );
    }

    return <g className="grid-lines">{lines}</g>;
  };

  const renderObject = (obj) => {
    const isSelected = obj.id === selectedObjectId;
    const transform = `rotate(${obj.rotation} ${obj.x + obj.width / 2} ${obj.y + obj.height / 2})`;

    return (
      <g
        key={obj.id}
        className={`room-object ${isSelected ? 'selected' : ''} ${tool === 'delete' ? 'deletable' : ''}`}
        transform={transform}
        onMouseDown={(e) => handleMouseDown(e, obj.id)}
        onTouchStart={(e) => handleMouseDown(e, obj.id)}
      >
        <rect
          x={obj.x}
          y={obj.y}
          width={obj.width}
          height={obj.height}
          fill={obj.color}
          stroke={isSelected ? '#4dabf7' : '#333'}
          strokeWidth={isSelected ? 2 : 1}
          rx={4}
          ry={4}
        />
        <text
          x={obj.x + obj.width / 2}
          y={obj.y + obj.height / 2}
          textAnchor="middle"
          dominantBaseline="central"
          fontSize={Math.min(obj.width, obj.height) * 0.5}
          fill="#333"
          pointerEvents="none"
        >
          {obj.icon}
        </text>
        {isSelected && (
          <>
            {/* Resize handles */}
            <rect
              className="resize-handle"
              x={obj.x - 4}
              y={obj.y - 4}
              width={8}
              height={8}
              fill="#4dabf7"
            />
            <rect
              className="resize-handle"
              x={obj.x + obj.width - 4}
              y={obj.y - 4}
              width={8}
              height={8}
              fill="#4dabf7"
            />
            <rect
              className="resize-handle"
              x={obj.x - 4}
              y={obj.y + obj.height - 4}
              width={8}
              height={8}
              fill="#4dabf7"
            />
            <rect
              className="resize-handle"
              x={obj.x + obj.width - 4}
              y={obj.y + obj.height - 4}
              width={8}
              height={8}
              fill="#4dabf7"
            />
          </>
        )}
      </g>
    );
  };

  return (
    <div className="canvas-container" style={{ transform: `scale(${zoom})` }}>
      <svg
        ref={canvasRef}
        className={`design-canvas ${isDragging ? 'dragging' : ''}`}
        width={room.width}
        height={room.height}
        viewBox={`0 0 ${room.width} ${room.height}`}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onTouchStart={handleMouseDown}
        onTouchMove={handleMouseMove}
      >
        {/* Room background */}
        <rect
          x={0}
          y={0}
          width={room.width}
          height={room.height}
          fill={room.backgroundColor}
        />

        {/* Grid */}
        {renderGrid()}

        {/* Room border */}
        <rect
          x={0}
          y={0}
          width={room.width}
          height={room.height}
          fill="none"
          stroke="#333"
          strokeWidth={2}
        />

        {/* Objects */}
        {objects.map(renderObject)}
      </svg>
    </div>
  );
}

export default Canvas;
