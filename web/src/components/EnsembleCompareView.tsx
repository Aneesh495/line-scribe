import React from 'react';
import { LineTranscript, PageDocument } from '../types';

interface Props {
  doc: PageDocument;
  selectedLine: LineTranscript | null;
}

export const EnsembleCompareView: React.FC<Props> = ({ doc, selectedLine }) => {
  const line = selectedLine ?? doc.lines[0] ?? null;
  if (!line) {
    return null;
  }

  const beams = line.lattice.beam_top_k || [];
  const priorFixes = line.words.flatMap((w) => w.prior_events || []);

  return (
    <div className="lattice-panel">
      <h3>Beam Hypotheses & Prior Audit ({line.line_id})</h3>
      <div className="stats-grid" style={{ marginBottom: 8 }}>
        <div>
          <span className="stat-label">Architecture</span>
          <strong>{line.lattice.model_architecture}</strong>
        </div>
        <div>
          <span className="stat-label">Seed / Temp</span>
          <strong>
            s{line.lattice.model_seed} / T={line.lattice.temperature.toFixed(2)}
          </strong>
        </div>
        <div>
          <span className="stat-label">Min Char Conf</span>
          <strong>{(line.lattice.min_char_confidence * 100).toFixed(1)}%</strong>
        </div>
      </div>

      <h4>Raw CTC vs Ranked Beam Candidates</h4>
      <ul className="beam-list">
        <li>
          <code>{line.lattice.raw_ctc_text}</code>{' '}
          <span className="badge badge-override">raw CTC greedy</span>
        </li>
        {beams.map(([txt, lp], idx) => (
          <li key={idx}>
            <code>{txt}</code>{' '}
            <span className="muted">(logp {lp.toFixed(2)})</span>
          </li>
        ))}
      </ul>

      {priorFixes.length > 0 && (
        <>
          <h4>Lexicon & Numeral/Glossary Guard Log</h4>
          <ul className="beam-list">
            {priorFixes.slice(0, 6).map((ev, i) => (
              <li key={i}>
                <code>{ev.original_word}</code> -&gt; <code>{ev.proposed_word}</code>{' '}
                <span
                  className={
                    ev.outcome === 'blocked_by_numeral_guard' ||
                    ev.outcome === 'blocked_by_glossary_protection'
                      ? 'badge badge-guard'
                      : 'badge badge-glossary'
                  }
                >
                  {ev.outcome}
                </span>{' '}
                <span className="muted">{ev.reason}</span>
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
};
