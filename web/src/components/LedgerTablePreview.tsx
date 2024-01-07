import React, { useEffect, useState } from 'react';
import { PageDocument } from '../types';

interface LedgerCellView {
  row_index: number;
  col_index: number;
  text: string;
  confidence: number;
  is_numeric_entry: boolean;
}

interface LedgerTableResponse {
  num_rows: number;
  num_columns: number;
  cells: LedgerCellView[];
}

export const LedgerTablePreview: React.FC<{ doc: PageDocument }> = ({ doc }) => {
  const [table, setTable] = useState<LedgerTableResponse | null>(null);

  useEffect(() => {
    let alive = true;
    fetch(`/api/pages/${encodeURIComponent(doc.page_id)}/ledger`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (alive && data) setTable(data);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [doc.page_id, doc.revisions.length]);

  if (!table || table.cells.length === 0) {
    return null;
  }

  return (
    <div className="lattice-panel">
      <h3>
        Aligned Column/Ledger View ({table.num_rows} rows x {table.num_columns} tracks)
      </h3>
      <div style={{ overflowX: 'auto' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
          <tbody>
            {Array.from({ length: Math.min(8, table.num_rows) }).map((_, r) => {
              const rowCells = table.cells.filter((c) => c.row_index === r);
              return (
                <tr key={r} style={{ borderBottom: '1px solid var(--border)' }}>
                  <td style={{ padding: '4px 6px', color: 'var(--muted)', width: 32 }}>#{r + 1}</td>
                  {rowCells.map((c) => (
                    <td key={`${r}-${c.col_index}`} style={{ padding: '4px 8px' }}>
                      <span className={c.is_numeric_entry ? 'badge badge-guard' : ''}>{c.text}</span>
                    </td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
