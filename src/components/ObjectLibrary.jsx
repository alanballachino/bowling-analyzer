import React, { useState } from 'react';
import './ObjectLibrary.css';

const objectCategories = {
  furniture: {
    name: 'Furniture',
    icon: '🪑',
    items: [
      { type: 'sofa', name: 'Sofa', width: 120, height: 50, color: '#8b7355', icon: '🛋️' },
      { type: 'chair', name: 'Chair', width: 40, height: 40, color: '#a0826d', icon: '🪑' },
      { type: 'table', name: 'Table', width: 80, height: 60, color: '#d4a574', icon: '🪵' },
      { type: 'desk', name: 'Desk', width: 100, height: 50, color: '#c4956a', icon: '📋' },
      { type: 'bed', name: 'Bed', width: 100, height: 140, color: '#e8d4c4', icon: '🛏️' },
      { type: 'bookshelf', name: 'Bookshelf', width: 80, height: 20, color: '#8b6914', icon: '📚' },
      { type: 'cabinet', name: 'Cabinet', width: 60, height: 30, color: '#9e7e5c', icon: '🗄️' },
      { type: 'wardrobe', name: 'Wardrobe', width: 80, height: 40, color: '#7a5c3e', icon: '👗' }
    ]
  },
  appliances: {
    name: 'Appliances',
    icon: '📺',
    items: [
      { type: 'tv', name: 'TV', width: 80, height: 10, color: '#2c3e50', icon: '📺' },
      { type: 'fridge', name: 'Fridge', width: 40, height: 40, color: '#bdc3c7', icon: '🧊' },
      { type: 'stove', name: 'Stove', width: 50, height: 50, color: '#34495e', icon: '🍳' },
      { type: 'washer', name: 'Washer', width: 40, height: 40, color: '#ecf0f1', icon: '🧺' },
      { type: 'ac', name: 'AC Unit', width: 60, height: 15, color: '#e0e0e0', icon: '❄️' }
    ]
  },
  fixtures: {
    name: 'Fixtures',
    icon: '🚿',
    items: [
      { type: 'toilet', name: 'Toilet', width: 30, height: 40, color: '#f5f5f5', icon: '🚽' },
      { type: 'sink', name: 'Sink', width: 40, height: 30, color: '#ecf0f1', icon: '🚰' },
      { type: 'bathtub', name: 'Bathtub', width: 70, height: 100, color: '#f0f0f0', icon: '🛁' },
      { type: 'shower', name: 'Shower', width: 50, height: 50, color: '#dfe6e9', icon: '🚿' }
    ]
  },
  decor: {
    name: 'Decor',
    icon: '🌱',
    items: [
      { type: 'plant', name: 'Plant', width: 30, height: 30, color: '#27ae60', icon: '🌱' },
      { type: 'rug', name: 'Rug', width: 100, height: 60, color: '#9b59b6', icon: '🟫' },
      { type: 'lamp', name: 'Lamp', width: 20, height: 20, color: '#f1c40f', icon: '💡' },
      { type: 'mirror', name: 'Mirror', width: 40, height: 10, color: '#bdc3c7', icon: '🪞' }
    ]
  },
  structural: {
    name: 'Structural',
    icon: '🚪',
    items: [
      { type: 'door', name: 'Door', width: 60, height: 10, color: '#8b4513', icon: '🚪' },
      { type: 'window', name: 'Window', width: 60, height: 8, color: '#87ceeb', icon: '🪟' },
      { type: 'wall', name: 'Wall', width: 100, height: 10, color: '#696969', icon: '🧱' },
      { type: 'column', name: 'Column', width: 20, height: 20, color: '#808080', icon: '🏛️' }
    ]
  }
};

function ObjectLibrary({ onAddObject }) {
  const [expandedCategory, setExpandedCategory] = useState('furniture');
  const [searchTerm, setSearchTerm] = useState('');

  const toggleCategory = (category) => {
    setExpandedCategory(expandedCategory === category ? null : category);
  };

  const filteredCategories = Object.entries(objectCategories).reduce((acc, [key, category]) => {
    if (!searchTerm) {
      acc[key] = category;
    } else {
      const filteredItems = category.items.filter(item =>
        item.name.toLowerCase().includes(searchTerm.toLowerCase())
      );
      if (filteredItems.length > 0) {
        acc[key] = { ...category, items: filteredItems };
      }
    }
    return acc;
  }, {});

  return (
    <div className="object-library">
      <div className="library-header">
        <h2>Objects</h2>
      </div>

      <div className="library-search">
        <input
          type="text"
          placeholder="Search objects..."
          value={searchTerm}
          onChange={(e) => setSearchTerm(e.target.value)}
        />
      </div>

      <div className="library-categories">
        {Object.entries(filteredCategories).map(([key, category]) => (
          <div key={key} className="category">
            <button
              className={`category-header ${expandedCategory === key ? 'expanded' : ''}`}
              onClick={() => toggleCategory(key)}
            >
              <span className="category-icon">{category.icon}</span>
              <span className="category-name">{category.name}</span>
              <span className="category-arrow">{expandedCategory === key ? '▼' : '▶'}</span>
            </button>

            {expandedCategory === key && (
              <div className="category-items">
                {category.items.map((item) => (
                  <button
                    key={item.type}
                    className="object-item"
                    onClick={() => onAddObject(item)}
                    title={`Add ${item.name}`}
                  >
                    <span className="object-icon">{item.icon}</span>
                    <span className="object-name">{item.name}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

export default ObjectLibrary;
