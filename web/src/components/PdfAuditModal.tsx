import React from 'react';
import { PdfAlignmentAudit } from '../types';

interface Props {
  audit: PdfAlignmentAudit | null;
  onRunAudit: () => void;
}

export const PdfAuditModal: React.FC<Props> = ({ audit, onRunAudit }) => {
  return (
    <div className="lattice-panel">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
        <h3 style={{ margin: 0 }}>Searchable PDF Span Alignment Audit</h3>
        <button type="button" onClick={onRunAudit}>
          Run PDF Audit
        </button>
      </div>
      {audit ? (
        <div>
          <div className="stats-grid" style={{ marginBottom: 8 }}>
            <div>
              <span className="stat-label">Verdict</span>
              <strong style={{ color: audit.passed ? '#0f766e' : '#dc2626' }}>
                {audit.passed ? 'PASSED' : 'FAILED'}
              </strong>
            </div>
            <div>
              <span className="stat-label">Matched Spans</span>
              <strong>
                {audit.matched_words} / {audit.expected_words}
              </strong>
            </div>
            <div>
              <span className="stat-label">Max Center Err / IoU</span>
              <strong>
                {audit.max_center_error_px.toFixed(2)} px / {audit.min_iou.toFixed(2)}
              </strong>
            </div>
          </div>
          {audit.mismatches.length > 0 && (
            <ul className="beam-list">
              {audit.mismatches.map((m, i) => (
                <li key={i} style={{ color: '#dc2626' }}>
                  {m}
                </li>
              ))}
            </ul>
          )}
        </div>
      ) : (
        <p className="muted" style={{ margin: 0, fontSize: 12 }}>
          Click Run PDF Audit to verify that generated invisible glyph boxes match edited transcripts within coordinate tolerances.
        </p>
      )}
    </div>
  );
};
