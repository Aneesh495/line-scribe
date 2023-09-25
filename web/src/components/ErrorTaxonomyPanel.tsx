import React from 'react';
import { PageDocument } from '../types';

interface Props {
  doc: PageDocument;
}

export const ErrorTaxonomyPanel: React.FC<Props> = ({ doc }) => {
  const allSpans = doc.lines.flatMap((l) => l.char_spans);
  const ligatureHits = allSpans.filter((c) => c.ligature_hint !== null);
  const ambigPairs = allSpans.filter((c) => c.ambiguity_pair !== null);
  const correctedWords = doc.lines.flatMap((l) =>
    l.words.filter((w) => w.corrected_text !== null && w.corrected_text !== w.recognized_text),
  );

  return (
    <div className="lattice-panel">
      <h3>Glyph Alignment &amp; Ligature Taxonomy</h3>
      <div className="stats-grid">
        <div>
          <span className="stat-label">Total Aligned Chars</span>
          <span>{allSpans.length}</span>
        </div>
        <div>
          <span className="stat-label">Ligature Warnings</span>
          <span>{ligatureHits.length}</span>
        </div>
        <div>
          <span className="stat-label">Human Corrections</span>
          <span>{correctedWords.length}</span>
        </div>
      </div>
      {ambigPairs.length > 0 && (
        <div className="sub-section">
          <h4>Top Visual Confusion Spans</h4>
          <ul className="beam-list">
            {ambigPairs.slice(0, 5).map((c, idx) => (
              <li key={idx}>
                <code>'{c.ch}'</code> ({(c.confidence * 100).toFixed(0)}%) pair=<code>{c.ambiguity_pair}</code>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
};
