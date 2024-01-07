import React, { useEffect, useState } from 'react';
import { PageDocument } from '../types';

interface ProvenanceReceipt {
  page_id: string;
  root_sha256: string;
  tip_sha256: string;
  link_count: number;
}

export const ProvenanceLedgerPanel: React.FC<{ doc: PageDocument }> = ({ doc }) => {
  const [chain, setChain] = useState<ProvenanceReceipt | null>(null);

  useEffect(() => {
    let alive = true;
    fetch(`/api/pages/${encodeURIComponent(doc.page_id)}/provenance-chain`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (alive && data) setChain(data);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [doc.page_id, doc.revisions.length]);

  return (
    <div className="lattice-panel">
      <h3>Cryptographic Provenance Chain</h3>
      <div className="stats-grid">
        <div>
          <span className="stat-label">Input SHA-256</span>
          <code>{doc.input_sha256.slice(0, 14)}</code>
        </div>
        <div>
          <span className="stat-label">Chain Tip Hash</span>
          <code>{chain ? chain.tip_sha256.slice(0, 14) : 'computing'}</code>
        </div>
        <div>
          <span className="stat-label">Signed Revisions</span>
          <strong>{chain ? chain.link_count : doc.revisions.length}</strong>
        </div>
      </div>
    </div>
  );
};
