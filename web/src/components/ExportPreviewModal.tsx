import React, { useState } from 'react';
import { PageDocument } from '../types';

interface Props {
  doc: PageDocument;
}

export const ExportPreviewModal: React.FC<Props> = ({ doc }) => {
  const [format, setFormat] = useState<'txt' | 'alto' | 'pdf'>('txt');
  const [previewText, setPreviewText] = useState<string>('');
  const [loading, setLoading] = useState(false);

  const loadPreview = async (fmt: 'txt' | 'alto') => {
    setFormat(fmt);
    setLoading(true);
    try {
      const res = await fetch(`/api/pages/${encodeURIComponent(doc.page_id)}/export/${fmt}`);
      const txt = await res.text();
      setPreviewText(txt.slice(0, 3500));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="lattice-panel">
      <div className="line-header">
        <h3>Export Preview &amp; Interchange Inspector</h3>
        <div className="line-actions">
          <button className="btn-sm" onClick={() => loadPreview('txt')}>Preview TXT</button>
          <button className="btn-sm" onClick={() => loadPreview('alto')}>Preview ALTO v4</button>
          <a className="btn-sm" href={`/api/pages/${encodeURIComponent(doc.page_id)}/export/pdf`} download>
            Download PDF
          </a>
        </div>
      </div>
      {loading && <p className="muted">Loading {format.toUpperCase()} preview...</p>}
      {previewText && (
        <pre
          style={{
            marginTop: 8,
            padding: 8,
            background: '#0f172a',
            color: '#e2e8f0',
            borderRadius: 6,
            fontSize: 11,
            maxHeight: 220,
            overflow: 'auto',
          }}
        >
          {previewText}
        </pre>
      )}
    </div>
  );
};
