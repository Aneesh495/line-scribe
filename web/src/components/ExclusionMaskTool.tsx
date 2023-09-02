import React, { useState } from 'react';
import { PageDocument } from '../types';

interface Props {
  doc: PageDocument;
  onToggleLineExcluded: (lineId: string, excluded: boolean) => void;
}

export const ExclusionMaskTool: React.FC<Props> = ({ doc, onToggleLineExcluded }) => {
  const [filterText, setFilterText] = useState('');
  const excludedLines = doc.layout.lines.filter((l) => l.excluded);
  const matching = doc.layout.lines.filter(
    (l) => !filterText.trim() || l.id.toLowerCase().includes(filterText.trim().toLowerCase()),
  );

  return (
    <div className="lattice-panel">
      <div className="line-header">
        <h3>Region Exclusion &amp; Margin Masking ({excludedLines.length} excluded)</h3>
        <input
          type="text"
          placeholder="Filter line id..."
          value={filterText}
          onChange={(e) => setFilterText(e.target.value)}
          style={{ fontSize: 12, padding: '3px 6px', borderRadius: 4, border: '1px solid #cbd5e1' }}
        />
      </div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 6 }}>
        {matching.map((seg) => (
          <button
            key={seg.id}
            className="btn-sm"
            style={{
              background: seg.excluded ? '#fee2e2' : '#f1f5f9',
              borderColor: seg.excluded ? '#ef4444' : '#cbd5e1',
            }}
            onClick={() => onToggleLineExcluded(seg.id, !seg.excluded)}
          >
            #{seg.reading_order + 1} {seg.id} ({seg.excluded ? 'Excluded' : 'Active'})
          </button>
        ))}
      </div>
    </div>
  );
};
