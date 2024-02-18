import React, { useEffect, useState } from 'react';
import { PageDocument } from '../types';

interface ConcordanceSummary {
  unique_terms: number;
  total_occurrences: number;
  entries: Record<
    string,
    {
      page_id: string;
      line_id: string;
      left_context: string;
      keyword: string;
      right_context: string;
      confidence: number;
    }[]
  >;
}

export const ConcordanceAndMetsPanel: React.FC<{ doc: PageDocument }> = ({ doc }) => {
  const [conc, setConc] = useState<ConcordanceSummary | null>(null);

  useEffect(() => {
    let alive = true;
    fetch('/api/concordance')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (alive && d) setConc(d);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [doc.page_id, doc.revisions.length]);

  const topTerms = conc ? Object.entries(conc.entries).slice(0, 6) : [];

  return (
    <div className="lattice-panel">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
        <h3 style={{ margin: 0 }}>KWIC Concordance &amp; METS/PREMIS</h3>
        <div style={{ display: 'flex', gap: 6 }}>
          <a className="btn-link" href="/api/concordance.csv" download>
            Concordance CSV
          </a>
          <a className="btn-link" href={`/api/pages/${encodeURIComponent(doc.page_id)}/export/mets`} download>
            METS XML
          </a>
        </div>
      </div>
      {conc ? (
        <>
          <p className="muted" style={{ fontSize: 12, margin: '0 0 6px' }}>
            {conc.unique_terms} indexed terms across {conc.total_occurrences} occurrences
          </p>
          <ul className="beam-list">
            {topTerms.map(([term, occs]) => {
              const first = occs[0];
              return (
                <li key={term}>
                  <strong>{term}</strong> ({occs.length}x):{' '}
                  <span className="muted">{first.left_context}</span> <code>{first.keyword}</code>{' '}
                  <span className="muted">{first.right_context}</span>
                </li>
              );
            })}
          </ul>
        </>
      ) : (
        <p className="muted" style={{ fontSize: 12, margin: 0 }}>
          Loading archive concordance index...
        </p>
      )}
    </div>
  );
};
