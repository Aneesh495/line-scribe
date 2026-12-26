import React from 'react';
import { WorklistItem } from '../types';

interface Props {
  pages: WorklistItem[];
  activePageId: string | null;
  onSelectPage: (pageId: string) => void;
  onRefresh: () => void;
  onExportActiveLearning: () => void;
}

export const BatchManager: React.FC<Props> = ({
  pages,
  activePageId,
  onSelectPage,
  onRefresh,
  onExportActiveLearning,
}) => {
  const counts = pages.reduce<Record<string, number>>((acc, p) => {
    acc[p.status] = (acc[p.status] || 0) + 1;
    return acc;
  }, {});

  return (
    <div className="lattice-panel">
      <div className="line-header">
        <h3>Worklist Queue &amp; Active Learning ({pages.length} pages)</h3>
        <div className="line-actions">
          <button className="btn-sm" onClick={onRefresh}>Refresh</button>
          <button className="btn-sm" onClick={onExportActiveLearning}>Export AL</button>
        </div>
      </div>
      <div style={{ display: 'flex', gap: 10, fontSize: 12, marginBottom: 8 }}>
        {Object.entries(counts).map(([st, n]) => (
          <span key={st} className="badge badge-override">
            {st}: {n}
          </span>
        ))}
      </div>
      <ul className="beam-list">
        {pages.map((p) => (
          <li
            key={p.page_id}
            onClick={() => onSelectPage(p.page_id)}
            style={{
              cursor: 'pointer',
              fontWeight: p.page_id === activePageId ? 700 : 400,
            }}
          >
            <code>{p.page_id}</code> ({p.source_filename}) [{p.status}]
          </li>
        ))}
      </ul>
    </div>
  );
};
