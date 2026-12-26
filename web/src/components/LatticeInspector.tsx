import React from 'react';
import { LineTranscript } from '../types';

interface Props {
  line: LineTranscript | undefined;
}

export const LatticeInspector: React.FC<Props> = ({ line }) => {
  if (!line) {
    return (
      <div className="lattice-panel">
        <p className="muted">Select a line to inspect CTC lattice emissions, beam hypotheses, and ligature ambiguity.</p>
      </div>
    );
  }

  const ambigChars = line.char_spans.filter((c) => c.is_ambiguous || c.ligature_hint);
  const priorEvents = line.words.flatMap((w) => w.prior_events);

  return (
    <div className="lattice-panel">
      <h3>Line Lattice &amp; Uncertainty: {line.line_id}</h3>
      <div className="stats-grid">
        <div>
          <span className="stat-label">Model</span>
          <span>{line.lattice.model_architecture} (seed {line.lattice.model_seed})</span>
        </div>
        <div>
          <span className="stat-label">Mean Conf / Entropy</span>
          <span>{(line.confidence * 100).toFixed(1)}% / {line.lattice.mean_entropy.toFixed(2)} nats</span>
        </div>
        <div>
          <span className="stat-label">Frames / Temp</span>
          <span>{line.lattice.num_frames} frames @ T={line.lattice.temperature.toFixed(2)}</span>
        </div>
      </div>

      {line.lattice.beam_top_k.length > 0 && (
        <div className="sub-section">
          <h4>Top-K Beam Hypotheses</h4>
          <ul className="beam-list">
            {line.lattice.beam_top_k.slice(0, 4).map(([txt, lp], idx) => (
              <li key={idx}>
                <code>{txt || '<empty>'}</code>
                <span className="muted">logP={lp.toFixed(2)}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {ambigChars.length > 0 && (
        <div className="sub-section">
          <h4>Ligature &amp; Character Ambiguity Flags</h4>
          <ul className="beam-list">
            {ambigChars.map((c) => (
              <li key={c.char_index}>
                <code>
                  idx {c.char_index}: '{c.ch}' ({(c.confidence * 100).toFixed(0)}%)
                </code>
                <span>{c.ligature_hint || c.ambiguity_pair || 'low confidence'}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {priorEvents.length > 0 && (
        <div className="sub-section">
          <h4>Language Prior &amp; Numeral Guard Log</h4>
          <ul className="beam-list">
            {priorEvents.map((ev, idx) => (
              <li key={idx}>
                <strong>{ev.outcome}</strong>: <code>{ev.original_word}</code> -&gt;{' '}
                <code>{ev.proposed_word}</code> ({ev.reason})
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
};
