import React from 'react';

interface Props {
  open: boolean;
  onClose: () => void;
}

export const KeyboardShortcutsModal: React.FC<Props> = ({ open, onClose }) => {
  if (!open) return null;
  const rows: [string, string][] = [
    ['J / K', 'Move focus to next or previous line in reading order'],
    ['Ctrl+Z / Ctrl+Y', 'Undo or redo latest immutable transcript revision'],
    ['M', 'Flag selected line as difficult hand for active-learning triage'],
    ['E', 'Toggle region exclusion mask on selected line'],
    ['A', 'Run Searchable PDF invisible text span audit'],
    ['?', 'Toggle this keyboard shortcut sheet'],
  ];

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        background: 'rgba(15, 23, 42, 0.55)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        zIndex: 50,
      }}
      onClick={onClose}
    >
      <div
        className="lattice-panel"
        style={{ width: 460, maxWidth: '92vw', padding: 18, background: '#fff' }}
        onClick={(e) => e.stopPropagation()}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
          <h3 style={{ margin: 0 }}>Workbench Keyboard Shortcuts</h3>
          <button type="button" onClick={onClose}>
            Close
          </button>
        </div>
        <table style={{ width: '100%', fontSize: 12, borderCollapse: 'collapse' }}>
          <tbody>
            {rows.map(([k, desc]) => (
              <tr key={k} style={{ borderBottom: '1px solid var(--border)' }}>
                <td style={{ padding: '6px 4px', width: 130 }}>
                  <code>{k}</code>
                </td>
                <td style={{ padding: '6px 4px' }}>{desc}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
