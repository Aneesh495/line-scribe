import React, { useState } from 'react';
import { api } from '../api';
import { PageDocument } from '../types';

interface SearchHitItem {
  page_id: string;
  source_filename: string;
  line_id: string;
  reading_order: number;
  matched_text: string;
  bm25_score: number;
}

interface Props {
  doc: PageDocument;
  onSelectPageLine: (pageId: string, lineId: string) => void;
}

export const IiifAndSearchPanel: React.FC<Props> = ({ doc, onSelectPageLine }) => {
  const [query, setQuery] = useState('ledger');
  const [hits, setHits] = useState<SearchHitItem[]>([]);
  const [searching, setSearching] = useState(false);

  const handleSearch = async (ev: React.FormEvent) => {
    ev.preventDefault();
    if (!query.trim()) return;
    setSearching(true);
    try {
      const res = await fetch(`/api/search?q=${encodeURIComponent(query)}&limit=8`);
      if (res.ok) {
        const data = await res.json();
        setHits(data.hits || []);
      }
    } finally {
      setSearching(false);
    }
  };

  return (
    <div className="lattice-panel">
      <h3>Archive BM25 Search & Standards Exports</h3>
      <form onSubmit={handleSearch} style={{ display: 'flex', gap: 6, marginBottom: 8 }}>
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search corrected & recognized archive..."
          style={{ flex: 1, padding: '4px 8px', fontSize: 12, borderRadius: 4, border: '1px solid var(--border)' }}
        />
        <button type="submit" disabled={searching}>
          {searching ? 'Searching...' : 'Search'}
        </button>
      </form>

      {hits.length > 0 && (
        <ul className="beam-list" style={{ marginBottom: 10 }}>
          {hits.map((h, i) => (
            <li
              key={`${h.page_id}-${h.line_id}-${i}`}
              style={{ cursor: 'pointer' }}
              onClick={() => onSelectPageLine(h.page_id, h.line_id)}
            >
              <strong>{h.source_filename}</strong> L{h.reading_order + 1}: <code>{h.matched_text}</code>{' '}
              <span className="muted">(BM25 {h.bm25_score.toFixed(2)})</span>
            </li>
          ))}
        </ul>
      )}

      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
        <a className="btn-link" href={`/api/pages/${encodeURIComponent(doc.page_id)}/export/iiif`} download>
          IIIF v3 JSON-LD
        </a>
        <a className="btn-link" href={`/api/pages/${encodeURIComponent(doc.page_id)}/export/page-xml`} download>
          PAGE-XML
        </a>
        <a className="btn-link" href={`/api/pages/${encodeURIComponent(doc.page_id)}/export/tei`} download>
          TEI P5
        </a>
        <a className="btn-link" href={`/api/pages/${encodeURIComponent(doc.page_id)}/export/hocr`} download>
          hOCR
        </a>
        <a className="btn-link" href={`/api/pages/${encodeURIComponent(doc.page_id)}/export/diff-html`} target="_blank" rel="noreferrer">
          Redline Diff HTML
        </a>
        <button type="button" onClick={() => void api.validateAlto(doc.page_id)}>
          Validate ALTO v4
        </button>
      </div>
    </div>
  );
};
