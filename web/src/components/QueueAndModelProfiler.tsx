import React, { useEffect, useState } from 'react';

interface ComputeProfile {
  architecture: string;
  input_width_px: number;
  total_macs: number;
  peak_activation_bytes: number;
  parameter_bytes: number;
}

export const QueueAndModelProfiler: React.FC = () => {
  const [profiles, setProfiles] = useState<ComputeProfile[]>([]);
  const [widthPx, setWidthPx] = useState(320);

  useEffect(() => {
    let alive = true;
    fetch(`/api/models/profile?width_px=${widthPx}`)
      .then((r) => (r.ok ? r.json() : []))
      .then((d) => {
        if (alive && Array.isArray(d)) setProfiles(d);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [widthPx]);

  return (
    <div className="lattice-panel">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
        <h3 style={{ margin: 0 }}>Architecture Compute Profile (H=48)</h3>
        <select value={widthPx} onChange={(e) => setWidthPx(Number(e.target.value))}>
          <option value={160}>W=160 px</option>
          <option value={320}>W=320 px</option>
          <option value={640}>W=640 px</option>
        </select>
      </div>
      <div className="stats-grid">
        {profiles.map((p) => (
          <div key={p.architecture}>
            <span className="stat-label">{p.architecture}</span>
            <strong>{(p.total_macs / 1_000_000).toFixed(2)}M MACs</strong>
            <div className="muted" style={{ fontSize: 11 }}>
              {(p.peak_activation_bytes / 1024).toFixed(1)} KB peak act
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
