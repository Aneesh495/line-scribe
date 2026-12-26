import React from 'react';
import { PageDocument } from '../types';

interface Props {
  doc: PageDocument;
  selectedLineId: string | null;
  selectedWordId: string | null;
  showOriginalBoxes: boolean;
  onSelectLine: (lineId: string) => void;
  onSelectWord: (lineId: string, wordId: string) => void;
}

export const PageCanvas: React.FC<Props> = ({
  doc,
  selectedLineId,
  selectedWordId,
  showOriginalBoxes,
  onSelectLine,
  onSelectWord,
}) => {
  const w = doc.original_width;
  const h = doc.original_height;

  return (
    <div className="canvas-frame">
      <div className="canvas-inner" style={{ aspectRatio: `${w} / ${h}` }}>
        <img
          src={`/api/pages/${encodeURIComponent(doc.page_id)}/image?t=${encodeURIComponent(doc.updated_at)}`}
          alt={doc.source_filename}
          className="page-img"
        />
        <svg className="overlay-svg" viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none">
          {/* Column bounding boxes */}
          {doc.layout.columns.map((col) => (
            <rect
              key={col.id}
              x={col.original_bbox.x}
              y={col.original_bbox.y}
              width={col.original_bbox.width}
              height={col.original_bbox.height}
              fill="none"
              stroke="#2b6cb0"
              strokeWidth={2}
              strokeDasharray="6 4"
              opacity={0.75}
            />
          ))}

          {/* Margin annotation regions */}
          {doc.layout.margin_annotations.map((m) => (
            <rect
              key={m.id}
              x={m.original_bbox.x}
              y={m.original_bbox.y}
              width={m.original_bbox.width}
              height={m.original_bbox.height}
              fill="rgba(217, 119, 6, 0.08)"
              stroke="#d97706"
              strokeWidth={2}
              strokeDasharray="4 3"
            />
          ))}

          {/* Line polygons and boxes */}
          {doc.layout.lines.map((seg) => {
            const tr = doc.lines.find((l) => l.line_id === seg.id);
            const isSelected = seg.id === selectedLineId;
            const isRejected = tr?.review_marker.kind === 'quality_rejected';
            const pts = seg.original_polygon.points.map((p) => `${p.x},${p.y}`).join(' ');
            const strokeColor = seg.excluded
              ? '#64748b'
              : isRejected
                ? '#dc2626'
                : seg.is_margin_annotation
                  ? '#d97706'
                  : isSelected
                    ? '#059669'
                    : '#0284c7';

            return (
              <g key={seg.id} onClick={() => onSelectLine(seg.id)} style={{ cursor: 'pointer' }}>
                {showOriginalBoxes && pts ? (
                  <polygon
                    points={pts}
                    fill={isSelected ? 'rgba(16, 185, 129, 0.14)' : 'rgba(2, 132, 199, 0.06)'}
                    stroke={strokeColor}
                    strokeWidth={isSelected ? 2.5 : 1.4}
                    strokeDasharray={seg.excluded || isRejected ? '5 3' : undefined}
                  />
                ) : (
                  <rect
                    x={seg.original_bbox.x}
                    y={seg.original_bbox.y}
                    width={seg.original_bbox.width}
                    height={seg.original_bbox.height}
                    fill={isSelected ? 'rgba(16, 185, 129, 0.14)' : 'transparent'}
                    stroke={strokeColor}
                    strokeWidth={isSelected ? 2.5 : 1.4}
                  />
                )}
                <text
                  x={Math.max(4, seg.original_bbox.x)}
                  y={Math.max(14, seg.original_bbox.y - 3)}
                  fill={strokeColor}
                  fontSize="12"
                  fontWeight="700"
                >
                  #{seg.reading_order + 1}
                </text>
              </g>
            );
          })}

          {/* Word boxes inside selected line */}
          {doc.lines
            .filter((l) => l.line_id === selectedLineId)
            .flatMap((l) =>
              l.words.map((wSpan) => {
                const active = wSpan.id === selectedWordId;
                return (
                  <rect
                    key={wSpan.id}
                    x={wSpan.original_bbox.x}
                    y={wSpan.original_bbox.y}
                    width={wSpan.original_bbox.width}
                    height={wSpan.original_bbox.height}
                    fill={active ? 'rgba(245, 158, 11, 0.25)' : 'rgba(16, 185, 129, 0.08)'}
                    stroke={wSpan.flagged_ambiguous ? '#dc2626' : active ? '#b45309' : '#059669'}
                    strokeWidth={active ? 2.2 : 1.1}
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelectWord(l.line_id, wSpan.id);
                    }}
                    style={{ cursor: 'pointer' }}
                  />
                );
              }),
            )}
        </svg>
      </div>
    </div>
  );
};
