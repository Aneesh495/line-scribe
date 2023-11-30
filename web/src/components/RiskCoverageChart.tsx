import React, { useMemo } from 'react';
import { PageDocument } from '../types';

interface Props {
  doc: PageDocument;
}

export const RiskCoverageChart: React.FC<Props> = ({ doc }) => {
  const bins = useMemo(() => {
    const words = doc.lines.flatMap((l) => l.words);
    const thresholds = [0.5, 0.6, 0.7, 0.8, 0.88, 0.94];
    return thresholds.map((th) => {
      const accepted = words.filter((w) => w.confidence >= th);
      const editedInAccepted = accepted.filter((w) => w.corrected_text !== null && w.corrected_text !== w.recognized_text).length;
      const cov = words.length > 0 ? accepted.length / words.length : 1;
      const errProxy = accepted.length > 0 ? editedInAccepted / accepted.length : 0;
      return { th, cov, errProxy, count: accepted.length };
    });
  }, [doc]);

  return (
    <div className="lattice-panel">
      <h3>Selective Coverage & Confidence Audit</h3>
      <div className="stats-grid" style={{ marginBottom: 8 }}>
        {bins.slice(0, 3).map((b) => (
          <div key={b.th}>
            <span className="stat-label">tau &gt;= {b.th.toFixed(2)}</span>
            <strong>
              {(b.cov * 100).toFixed(0)}% cov ({b.count} words)
            </strong>
          </div>
        ))}
      </div>
      <div style={{ display: 'flex', gap: 6, alignItems: 'flex-end', height: 52, paddingTop: 6 }}>
        {bins.map((b) => (
          <div key={b.th} style={{ flex: 1, textAlign: 'center' }}>
            <div
              style={{
                height: `${Math.max(6, Math.round(b.cov * 42))}px`,
                background: '#0f766e',
                borderRadius: 3,
                opacity: 0.85,
              }}
              title={`tau=${b.th} cov=${(b.cov * 100).toFixed(1)}% edit-rate=${(b.errProxy * 100).toFixed(1)}%`}
            />
            <span style={{ fontSize: 10, color: 'var(--muted)' }}>{b.th.toFixed(1)}</span>
          </div>
        ))}
      </div>
    </div>
  );
};
