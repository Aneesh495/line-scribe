import React, { useMemo } from 'react';
import { PageDocument } from '../types';

export const GlossaryManagerPanel: React.FC<{ doc: PageDocument }> = ({ doc }) => {
  const protectedWords = useMemo(
    () =>
      doc.lines.flatMap((l) =>
        l.words
          .filter((w) => w.protected_by_glossary || w.prior_events.length > 0)
          .map((w) => ({ lineId: l.line_id, word: w.effective_text, raw: w.recognized_text, prot: w.protected_by_glossary })),
      ),
    [doc],
  );

  return (
    <div className="lattice-panel">
      <h3>Numeral &amp; Glossary Protection Audit</h3>
      <p style={{ fontSize: 12, margin: '0 0 6px' }} className="muted">
        Active glossary terms: {doc.glossary.length > 0 ? doc.glossary.join(', ') : 'none supplied'}
      </p>
      {protectedWords.length > 0 ? (
        <ul className="beam-list">
          {protectedWords.slice(0, 6).map((p, i) => (
            <li key={i}>
              <code>{p.raw}</code> -&gt; <strong>{p.word}</strong>{' '}
              <span className="badge badge-glossary">
                {p.prot ? 'glossary protected' : 'prior guarded'}
              </span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="muted" style={{ fontSize: 12, margin: 0 }}>
          No lexical substitution overrides or numeral guard blocks logged on this page.
        </p>
      )}
    </div>
  );
};
