import React from 'react';
import { PageDocument } from '../types';

interface Props {
  doc: PageDocument;
}

export const CalibrationMetricsView: React.FC<Props> = ({ doc }) => {
  const allWords = doc.lines.flatMap((l) => l.words);
  const uncertainWords = allWords.filter((w) => w.uncertain);
  const guardedEvents = allWords.flatMap((w) =>
    w.prior_events.filter(
      (ev) =>
        ev.outcome === 'blocked_by_numeral_guard' ||
        ev.outcome === 'blocked_by_glossary_protection' ||
        ev.outcome === 'flagged_ambiguous',
    ),
  );
  const rejectedLines = doc.lines.filter((l) => l.review_marker.kind === 'quality_rejected');

  return (
    <div className="lattice-panel">
      <h3>Uncertainty, Guardrails &amp; Script Gate Summary</h3>
      <div className="stats-grid">
        <div>
          <span className="stat-label">Uncertain Words</span>
          <span>{uncertainWords.length} / {allWords.length}</span>
        </div>
        <div>
          <span className="stat-label">Numeral / Glossary Guards</span>
          <span>{guardedEvents.length} triggers</span>
        </div>
        <div>
          <span className="stat-label">Quality Rejected Lines</span>
          <span>{rejectedLines.length} / {doc.lines.length}</span>
        </div>
      </div>
      {guardedEvents.length > 0 && (
        <div className="sub-section">
          <h4>Protected Tokens</h4>
          <ul className="beam-list">
            {guardedEvents.slice(0, 6).map((ev, i) => (
              <li key={i}>
                <strong>{ev.outcome}</strong>: <code>{ev.original_word}</code> ({ev.reason})
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
};
