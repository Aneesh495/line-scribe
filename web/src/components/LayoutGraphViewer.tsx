import React, { useMemo, useState } from 'react';
import { PageDocument } from '../types';

interface Props {
  doc: PageDocument;
  onSelectLine: (lineId: string) => void;
}

export const LayoutGraphViewer: React.FC<Props> = ({ doc, onSelectLine }) => {
  const [space, setSpace] = useState<'dewarped' | 'original'>('dewarped');
  const w = space === 'dewarped' ? doc.dewarped_width : doc.original_width;
  const h = space === 'dewarped' ? doc.dewarped_height : doc.original_height;

  const lineBoxMap = useMemo(() => {
    const map = new Map<string, { cx: number; cy: number }>();
    for (const seg of doc.layout.lines) {
      const b = space === 'dewarped' ? seg.dewarped_bbox : seg.original_bbox;
      map.set(seg.id, { cx: b.x + b.width * 0.5, cy: b.y + b.height * 0.5 });
    }
    return map;
  }, [doc, space]);

  return (
    <div className="lattice-panel">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
        <h3 style={{ margin: 0 }}>Reading-Order DAG & Columns ({doc.layout.columns.length} cols, {doc.layout.margin_annotations.length} margin)</h3>
        <button type="button" onClick={() => setSpace((s) => (s === 'dewarped' ? 'original' : 'dewarped'))}>
          View: {space}
        </button>
      </div>
      <svg
        viewBox={`0 0 ${Math.max(100, w)} ${Math.max(100, h)}`}
        style={{ width: '100%', maxHeight: 260, background: '#f8fafc', border: '1px solid var(--border)', borderRadius: 6 }}
      >
        {doc.layout.columns.map((c) => {
          const b = space === 'dewarped' ? c.bbox : c.original_bbox;
          return (
            <rect
              key={c.id}
              x={b.x}
              y={b.y}
              width={b.width}
              height={b.height}
              fill="rgba(15, 118, 110, 0.06)"
              stroke="#0f766e"
              strokeWidth={1.5}
              strokeDasharray="6 4"
            />
          );
        })}
        {doc.layout.lines.map((seg) => {
          const b = space === 'dewarped' ? seg.dewarped_bbox : seg.original_bbox;
          return (
            <rect
              key={seg.id}
              x={b.x}
              y={b.y}
              width={b.width}
              height={b.height}
              fill={seg.is_margin_annotation ? 'rgba(217, 119, 6, 0.16)' : 'rgba(37, 99, 235, 0.12)'}
              stroke={seg.is_margin_annotation ? '#d97706' : '#2563eb'}
              strokeWidth={1.2}
              style={{ cursor: 'pointer' }}
              onClick={() => onSelectLine(seg.id)}
            />
          );
        })}
        {doc.layout.reading_order_edges.map((e, i) => {
          const u = lineBoxMap.get(e.from_line_id);
          const v = lineBoxMap.get(e.to_line_id);
          if (!u || !v) return null;
          return (
            <line
              key={i}
              x1={u.cx}
              y1={u.cy}
              x2={v.cx}
              y2={v.cy}
              stroke={e.relation.includes('margin') ? '#d97706' : '#0f172a'}
              strokeWidth={1.4}
              opacity={0.7}
            />
          );
        })}
      </svg>
    </div>
  );
};
