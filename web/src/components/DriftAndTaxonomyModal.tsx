import React, { useEffect, useState } from 'react';
import { PageDocument } from '../types';

interface TaxonomySummary {
  total_lines: number;
  exact_lines: number;
  insertions: number;
  deletions: number;
  substitutions: number;
  digit_confusions: number;
  case_only_errors: number;
  ligature_confusions: number;
}

export const DriftAndTaxonomyModal: React.FC<{ doc: PageDocument }> = ({ doc }) => {
  const [tax, setTax] = useState<TaxonomySummary | null>(null);

  useEffect(() => {
    let alive = true;
    fetch(`/api/pages/${encodeURIComponent(doc.page_id)}/taxonomy`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (alive && d) setTax(d);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [doc.page_id, doc.revisions.length]);

  if (!tax) return null;

  return (
    <div className="lattice-panel">
      <h3>Error Taxonomy &amp; Ligature Audit</h3>
      <div className="stats-grid">
        <div>
          <span className="stat-label">Exact / Subst</span>
          <strong>
            {tax.exact_lines} / {tax.substitutions}
          </strong>
        </div>
        <div>
          <span className="stat-label">Digit Confusions</span>
          <strong>{tax.digit_confusions}</strong>
        </div>
        <div>
          <span className="stat-label">Ligature / Case</span>
          <strong>
            {tax.ligature_confusions} / {tax.case_only_errors}
          </strong>
        </div>
      </div>
    </div>
  );
};
