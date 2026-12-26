import React, { useState } from 'react';
import { LineTranscript, PageDocument, WordSpan } from '../types';

interface Props {
  doc: PageDocument;
  selectedLineId: string | null;
  selectedWordId: string | null;
  groupSelection: Record<string, boolean>;
  onSelectLine: (lineId: string) => void;
  onSelectWord: (lineId: string, wordId: string) => void;
  onToggleGroupWord: (key: string) => void;
  onCorrectWord: (lineId: string, wordId: string, newText: string) => void;
  onApplyGroupEdit: (replacementText: string) => void;
  onOverrideQuality: (lineId: string) => void;
  onExcludeLine: (lineId: string, excluded: boolean) => void;
  onMarkDifficult: (lineId: string) => void;
}

export const TranscriptEditor: React.FC<Props> = ({
  doc,
  selectedLineId,
  selectedWordId,
  groupSelection,
  onSelectLine,
  onSelectWord,
  onToggleGroupWord,
  onCorrectWord,
  onApplyGroupEdit,
  onOverrideQuality,
  onExcludeLine,
  onMarkDifficult,
}) => {
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [groupDraft, setGroupDraft] = useState('');

  const selectedCount = Object.values(groupSelection).filter(Boolean).length;

  const renderWordChip = (line: LineTranscript, w: WordSpan) => {
    const isSel = w.id === selectedWordId;
    const key = `${line.line_id}::${w.id}`;
    const checked = Boolean(groupSelection[key]);
    const hasEdit = w.corrected_text !== null && w.corrected_text !== w.recognized_text;
    const draftVal = drafts[w.id] ?? w.effective_text;

    return (
      <div
        key={w.id}
        className={`word-chip ${isSel ? 'selected' : ''} ${w.uncertain ? 'uncertain' : ''} ${hasEdit ? 'corrected' : ''}`}
        onClick={() => onSelectWord(line.line_id, w.id)}
      >
        <div className="word-chip-top">
          <input
            type="checkbox"
            checked={checked}
            onChange={() => onToggleGroupWord(key)}
            title="Include in group selection"
            onClick={(e) => e.stopPropagation()}
          />
          <span className="word-chars">
            {w.char_spans.length > 0
              ? w.char_spans.map((cs) => (
                  <span
                    key={cs.char_index}
                    className={`ch-cell ${cs.uncertain ? 'ch-uncertain' : ''} ${cs.is_ambiguous ? 'ch-ambig' : ''}`}
                    title={`'${cs.ch}' conf=${(cs.confidence * 100).toFixed(1)}% H=${cs.entropy.toFixed(2)}${cs.ambiguity_pair ? ` pair=${cs.ambiguity_pair}` : ''}${cs.ligature_hint ? ` (${cs.ligature_hint})` : ''}`}
                  >
                    {cs.ch}
                  </span>
                ))
              : w.effective_text}
          </span>
          <span className="conf-pill">{(w.confidence * 100).toFixed(0)}%</span>
          {w.protected_by_glossary && <span className="badge badge-glossary">GLOSSARY</span>}
          {w.prior_events.some((ev) => ev.outcome === 'blocked_by_numeral_guard') && (
            <span className="badge badge-guard" title="Numeral/Name Guard prevented prior rewrite">
              NUMERAL GUARD
            </span>
          )}
        </div>
        {isSel && (
          <div className="word-edit-row" onClick={(e) => e.stopPropagation()}>
            <input
              type="text"
              value={draftVal}
              onChange={(e) => setDrafts({ ...drafts, [w.id]: e.target.value })}
              onKeyDown={(e) => {
                if (e.key === 'Enter') onCorrectWord(line.line_id, w.id, draftVal);
              }}
            />
            <button onClick={() => onCorrectWord(line.line_id, w.id, draftVal)}>Save</button>
          </div>
        )}
      </div>
    );
  };

  const sortedLines = [...doc.lines].sort((a, b) => a.reading_order - b.reading_order);

  return (
    <div className="transcript-panel">
      {selectedCount > 0 && (
        <div className="group-bar">
          <span>{selectedCount} words selected</span>
          <input
            type="text"
            placeholder="Group replacement text..."
            value={groupDraft}
            onChange={(e) => setGroupDraft(e.target.value)}
          />
          <button
            onClick={() => {
              if (groupDraft.trim()) {
                onApplyGroupEdit(groupDraft.trim());
                setGroupDraft('');
              }
            }}
          >
            Apply Group Edit
          </button>
        </div>
      )}

      {sortedLines.map((line) => {
        const seg = doc.layout.lines.find((s) => s.id === line.line_id);
        const excluded = Boolean(seg?.excluded);
        const isRejected = line.review_marker.kind === 'quality_rejected';
        const isSelected = line.line_id === selectedLineId;

        return (
          <div
            key={line.line_id}
            className={`line-card ${isSelected ? 'line-selected' : ''} ${excluded ? 'line-excluded' : ''}`}
            onClick={() => onSelectLine(line.line_id)}
          >
            <div className="line-header">
              <div className="line-title">
                <span className="order-tag">#{line.reading_order + 1}</span>
                <strong>{line.line_id}</strong>
                {line.is_margin_annotation && <span className="badge badge-margin">MARGIN</span>}
                {isRejected && <span className="badge badge-reject">QUALITY REJECTED</span>}
                {line.review_marker.kind === 'user_overridden' && (
                  <span className="badge badge-override">OVERRIDDEN</span>
                )}
                {line.review_marker.kind === 'difficult_hand' && (
                  <span className="badge badge-difficult">DIFFICULT HAND</span>
                )}
              </div>
              <div className="line-actions" onClick={(e) => e.stopPropagation()}>
                {isRejected && (
                  <button className="btn-sm" onClick={() => onOverrideQuality(line.line_id)}>
                    Override Rejection
                  </button>
                )}
                <button className="btn-sm" onClick={() => onMarkDifficult(line.line_id)}>
                  Difficult
                </button>
                <button className="btn-sm" onClick={() => onExcludeLine(line.line_id, !excluded)}>
                  {excluded ? 'Restore' : 'Exclude'}
                </button>
              </div>
            </div>

            <div className="word-flow">{line.words.map((w) => renderWordChip(line, w))}</div>

            <div className="lineage-meta">
              <span>Recognized: <code>{line.recognized_text}</code></span>
              {line.corrected_text && (
                <span>Corrected: <code>{line.corrected_text}</code></span>
              )}
              <span>Lineage: <code>{line.confidence_lineage_hash.slice(0, 12)}</code></span>
            </div>
          </div>
        );
      })}
    </div>
  );
};
