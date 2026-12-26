import React from 'react';
import { PageDocument } from '../types';

interface Props {
  doc: PageDocument;
  onUndo: () => void;
  onRedo: () => void;
}

export const RevisionHistoryDrawer: React.FC<Props> = ({ doc, onUndo, onRedo }) => {
  const editedLines = doc.lines.filter((l) => l.corrected_text !== null);

  return (
    <div className="lattice-panel">
      <div className="line-header">
        <h3>Revision Lineage &amp; Audit ({doc.undo_cursor}/{doc.revisions.length})</h3>
        <div className="line-actions">
          <button className="btn-sm" onClick={onUndo} disabled={doc.undo_cursor === 0}>
            Undo
          </button>
          <button className="btn-sm" onClick={onRedo} disabled={doc.undo_cursor >= doc.revisions.length}>
            Redo
          </button>
        </div>
      </div>
      {doc.revisions.length === 0 ? (
        <p className="muted">No manual corrections applied yet. Recognized text remains immutable.</p>
      ) : (
        <ul className="beam-list">
          {doc.revisions.map((rev, idx) => {
            const active = idx < doc.undo_cursor;
            return (
              <li key={rev.revision_id} style={{ opacity: active ? 1 : 0.45 }}>
                <strong>{rev.action}</strong> on <code>{rev.word_id ?? rev.line_id}</code>:{' '}
                <code>{rev.recognized_text}</code> -&gt; <code>{rev.corrected_text ?? '<none>'}</code>
              </li>
            );
          })}
        </ul>
      )}
      {editedLines.length > 0 && (
        <div className="sub-section">
          <h4>Lines with Separate Corrected Layer ({editedLines.length})</h4>
          <ul className="beam-list">
            {editedLines.map((l) => (
              <li key={l.line_id}>
                <code>{l.line_id}</code>: raw=<code>{l.recognized_text}</code> | corr=<code>{l.corrected_text}</code>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
};
