import React from 'react';

const SCRIPT_GATES = [
  { script: 'English Latin', gate: 'G-SCRIPT-EN-LATIN', status: 'Active' },
  { script: 'Cyrillic', gate: 'G-SCRIPT-CYRILLIC', status: 'GatedPendingCorpus' },
  { script: 'Greek', gate: 'G-SCRIPT-GREEK', status: 'GatedPendingCorpus' },
  { script: 'Arabic', gate: 'G-SCRIPT-ARABIC', status: 'GatedPendingCorpus' },
  { script: 'Devanagari', gate: 'G-SCRIPT-DEVANAGARI', status: 'GatedPendingCorpus' },
  { script: 'CJK', gate: 'G-SCRIPT-CJK', status: 'GatedPendingCorpus' },
];

export const ScriptGateMatrix: React.FC = () => {
  return (
    <div className="lattice-panel">
      <h3>Script Support &amp; Independent Gate Matrix</h3>
      <ul className="beam-list">
        {SCRIPT_GATES.map((sg) => (
          <li key={sg.gate} style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
            <span>
              <strong>{sg.script}</strong> (<code>{sg.gate}</code>)
            </span>
            <span className={`badge ${sg.status === 'Active' ? 'badge-glossary' : 'badge-margin'}`}>
              {sg.status}
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
};
