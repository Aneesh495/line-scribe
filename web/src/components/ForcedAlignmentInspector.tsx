import React from 'react';
import { LineTranscript } from '../types';

export const ForcedAlignmentInspector: React.FC<{ line: LineTranscript | null }> = ({ line }) => {
  if (!line || !line.char_spans || line.char_spans.length === 0) {
    return null;
  }

  return (
    <div className="lattice-panel">
      <h3>Character-to-Frame Forced Alignment ({line.line_id})</h3>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
        {line.char_spans.slice(0, 36).map((cs) => (
          <div
            key={cs.char_index}
            style={{
              border: '1px solid var(--border)',
              borderRadius: 4,
              padding: '2px 5px',
              fontSize: 11,
              background: cs.uncertain ? '#fef3c7' : '#ffffff',
            }}
            title={`frames ${cs.frame_start}..${cs.frame_end} conf=${(cs.confidence * 100).toFixed(1)}% H=${cs.entropy.toFixed(2)}`}
          >
            <code>{cs.ch === ' ' ? '_' : cs.ch}</code>{' '}
            <span className="muted" style={{ fontSize: 9 }}>
              f{cs.frame_start}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
};
