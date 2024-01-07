import React, { useEffect, useState } from 'react';

interface CorpusHealth {
  overall: {
    page_count: number;
    line_count: number;
    corrected_word_count: number;
    glossary_protected_words: number;
    blocked_numeral_rewrites: number;
    mean_confidence: number;
    max_round_trip_err_px: number;
  };
  multi_column_pages: {
    page_count: number;
    mean_confidence: number;
  };
}

export const AblationDashboard: React.FC<{ revisionKey: number }> = ({ revisionKey }) => {
  const [health, setHealth] = useState<CorpusHealth | null>(null);

  useEffect(() => {
    let alive = true;
    fetch('/api/corpus/health')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (alive && d) setHealth(d);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [revisionKey]);

  if (!health) return null;

  return (
    <div className="lattice-panel">
      <h3>Workbench Corpus Telemetry & Prior Guards</h3>
      <div className="stats-grid">
        <div>
          <span className="stat-label">Indexed Pages / Lines</span>
          <strong>
            {health.overall.page_count} / {health.overall.line_count}
          </strong>
        </div>
        <div>
          <span className="stat-label">User Edits / Glossary Prot</span>
          <strong>
            {health.overall.corrected_word_count} / {health.overall.glossary_protected_words}
          </strong>
        </div>
        <div>
          <span className="stat-label">Numeral Guards / Max RT</span>
          <strong>
            {health.overall.blocked_numeral_rewrites} / {health.overall.max_round_trip_err_px.toFixed(3)} px
          </strong>
        </div>
      </div>
    </div>
  );
};
