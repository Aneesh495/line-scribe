import React from 'react';
import { PageDocument } from '../types';

interface Props {
  doc: PageDocument;
  onToggleExclude: (lineId: string, excluded: boolean) => void;
}

export const InteractiveExclusionOverlay: React.FC<Props> = ({ doc, onToggleExclude }) => {
  const excludedLines = doc.layout.lines.filter((l) => l.excluded);
  const marginLines = doc.layout.lines.filter((l) => l.is_margin_annotation);

  return (
    <div className="lattice-panel">
      <h3>Region & Margin Exclusion Controls</h3>
      <div className="stats-grid" style={{ marginBottom: 8 }}>
        <div>
          <span className="stat-label">Active / Excluded</span>
          <strong>
            {doc.layout.lines.length - excludedLines.length} / {excludedLines.length}
          </strong>
        </div>
        <div>
          <span className="stat-label">Margins</span>
          <strong>{marginLines.length}</strong>
        </div>
        <div>
          <span className="stat-label">User Masks</span>
          <strong>{doc.layout.exclusion_masks?.length ?? 0}</strong>
        </div>
      </div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
        {doc.layout.lines.slice(0, 10).map((seg) => (
          <button
            key={seg.id}
            type="button"
            style={{
              fontSize: 11,
              background: seg.excluded ? '#fee2e2' : '#f1f5f9',
              color: seg.excluded ? '#991b1b' : '#0f172a',
            }}
            onClick={() => onToggleExclude(seg.id, !seg.excluded)}
          >
            {seg.id} {seg.excluded ? '(excluded)' : '(keep)'}
          </button>
        ))}
      </div>
    </div>
  );
};
