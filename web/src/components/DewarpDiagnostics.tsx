import React from 'react';
import { PageDocument } from '../types';

interface Props {
  doc: PageDocument;
}

export const DewarpDiagnostics: React.FC<Props> = ({ doc }) => {
  return (
    <div className="lattice-panel">
      <h3>Geometric Dewarp &amp; Round-Trip Audit</h3>
      <div className="stats-grid">
        <div>
          <span className="stat-label">Original Photo</span>
          <span>{doc.original_width} x {doc.original_height} px</span>
        </div>
        <div>
          <span className="stat-label">Dewarped Canvas</span>
          <span>{doc.dewarped_width} x {doc.dewarped_height} px</span>
        </div>
        <div>
          <span className="stat-label">Round-Trip Max Error</span>
          <span>
            {doc.round_trip_audit.max_error_px.toFixed(5)} px (
            {doc.round_trip_audit.passed ? 'PASS' : 'FAIL'} &lt;= {doc.round_trip_audit.tolerance_px} px)
          </span>
        </div>
      </div>
      <div className="sub-section">
        <h4>Layout &amp; Capture Telemetry</h4>
        <ul className="beam-list">
          <li>Detected Deskew Angle: <code>{doc.layout.detected_rotation_deg.toFixed(2)} deg</code></li>
          <li>Ruled Lines Suppressed: <code>{String(doc.layout.ruled_lines_detected)}</code></li>
          <li>Faded Paper Score: <code>{doc.layout.faded_paper_score.toFixed(3)}</code></li>
          <li>
            81-Point Mean Inverse Error: <code>{doc.round_trip_audit.mean_error_px.toFixed(5)} px</code>
          </li>
        </ul>
      </div>
    </div>
  );
};
