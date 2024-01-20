import React from 'react';
import { WorklistItem } from '../types';

export const BatchProgressPanel: React.FC<{ pages: WorklistItem[] }> = ({ pages }) => {
  const counts = pages.reduce<Record<string, number>>((acc, p) => {
    acc[p.status] = (acc[p.status] || 0) + 1;
    return acc;
  }, {});

  return (
    <div className="lattice-panel">
      <h3>SQLite Worklist Stage Breakdown</h3>
      <div className="stats-grid">
        <div>
          <span className="stat-label">Total Queued</span>
          <strong>{pages.length}</strong>
        </div>
        <div>
          <span className="stat-label">Recognized / Reviewed</span>
          <strong>{(counts['recognized'] || 0) + (counts['reviewed'] || 0)}</strong>
        </div>
        <div>
          <span className="stat-label">Failed / Interrupted</span>
          <strong>{(counts['failed'] || 0) + (counts['interrupted'] || 0)}</strong>
        </div>
      </div>
    </div>
  );
};
