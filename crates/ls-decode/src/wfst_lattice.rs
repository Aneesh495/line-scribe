use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use ls_types::LineLattice;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WfstArc {
    pub from: usize,
    pub to: usize,
    pub symbol: Option<char>,
    pub acoustic_cost: f32,
    pub lm_cost: f32,
}

impl WfstArc {
    pub fn total_cost(&self) -> f32 {
        self.acoustic_cost + self.lm_cost
    }
}

/// Weighted Finite-State Transducer acoustic + prior lattice built from frame emissions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WfstLattice {
    pub start_state: usize,
    pub final_state: usize,
    pub num_states: usize,
    pub arcs: Vec<WfstArc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatticeShortestPath {
    pub text: String,
    pub total_cost: f32,
    pub normalized_prob: f32,
    pub arc_count: usize,
}

#[derive(Clone, PartialEq)]
struct HeapItem {
    cost: f32,
    state: usize,
}

impl Eq for HeapItem {}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.total_cmp(&self.cost).then_with(|| self.state.cmp(&other.state))
    }
}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl WfstLattice {
    /// Construct a frame-synchronous sausage/WFST lattice from `LineLattice`, adding epsilon/blank arcs
    /// and top-K symbol transitions per frame with optional unigram cost adjustment.
    pub fn from_line_lattice(
        lattice: &LineLattice,
        char_prior_bonus: Option<&HashMap<char, f32>>,
    ) -> Self {
        let t_len = lattice.frames.len();
        let mut arcs = Vec::with_capacity(t_len * 6);
        let mut prev_emitted_state = 0usize;
        let _ = &mut prev_emitted_state;

        for (t, f) in lattice.frames.iter().enumerate() {
            let blank_cost = -f.blank_prob.max(1e-6).ln();
            arcs.push(WfstArc {
                from: t,
                to: t + 1,
                symbol: None,
                acoustic_cost: blank_cost,
                lm_cost: 0.0,
            });
            for c in &f.top_k {
                let ac = -c.prob.max(1e-6).ln();
                let bonus = char_prior_bonus
                    .and_then(|m| m.get(&c.ch))
                    .copied()
                    .unwrap_or(0.0);
                arcs.push(WfstArc {
                    from: t,
                    to: t + 1,
                    symbol: Some(c.ch),
                    acoustic_cost: ac,
                    lm_cost: -bonus,
                });
            }
        }

        Self {
            start_state: 0,
            final_state: t_len,
            num_states: t_len + 1,
            arcs,
        }
    }

    /// Extract exact minimum-cost path via Dijkstra in tropical semiring, collapsing consecutive duplicate symbols.
    pub fn shortest_path(&self) -> LatticeShortestPath {
        let mut adj: Vec<Vec<&WfstArc>> = vec![Vec::new(); self.num_states];
        for arc in &self.arcs {
            if arc.from < self.num_states && arc.to < self.num_states {
                adj[arc.from].push(arc);
            }
        }

        let mut dist = vec![f32::INFINITY; self.num_states];
        let mut parent: Vec<Option<(usize, Option<char>)>> = vec![None; self.num_states];
        dist[self.start_state] = 0.0;

        let mut pq = BinaryHeap::new();
        pq.push(HeapItem {
            cost: 0.0,
            state: self.start_state,
        });

        while let Some(HeapItem { cost, state }) = pq.pop() {
            if cost > dist[state] {
                continue;
            }
            if state == self.final_state {
                break;
            }
            for &arc in &adj[state] {
                let next_c = cost + arc.total_cost();
                if next_c < dist[arc.to] {
                    dist[arc.to] = next_c;
                    parent[arc.to] = Some((arc.from, arc.symbol));
                    pq.push(HeapItem {
                        cost: next_c,
                        state: arc.to,
                    });
                }
            }
        }

        if !dist[self.final_state].is_finite() {
            return LatticeShortestPath {
                text: String::new(),
                total_cost: f32::INFINITY,
                normalized_prob: 0.0,
                arc_count: 0,
            };
        }

        let mut raw_syms = Vec::new();
        let mut cur = self.final_state;
        let mut arc_cnt = 0usize;
        while cur != self.start_state {
            if let Some((prev, sym)) = parent[cur] {
                raw_syms.push(sym);
                arc_cnt += 1;
                cur = prev;
            } else {
                break;
            }
        }
        raw_syms.reverse();

        // CTC collapse rule: merge adjacent identical characters unless separated by None (blank)
        let mut collapsed = String::new();
        let mut prev_sym: Option<char> = None;
        for sym in raw_syms {
            if let Some(ch) = sym {
                if prev_sym != Some(ch) {
                    collapsed.push(ch);
                }
            }
            prev_sym = sym;
        }

        let best_cost = dist[self.final_state];
        let norm_prob = (-best_cost / (arc_cnt.max(1) as f32)).exp().clamp(0.0, 1.0);
        LatticeShortestPath {
            text: collapsed.trim().to_string(),
            total_cost: best_cost,
            normalized_prob: norm_prob,
            arc_count: arc_cnt,
        }
    }

    /// Serialize WFST lattice to standard Graphviz DOT representation for debugging beam forks.
    pub fn to_graphviz_dot(&self, label: &str) -> String {
        let mut out = format!("digraph \"{label}\" {{\n  rankdir=LR;\n");
        for arc in &self.arcs {
            let sym_lbl = match arc.symbol {
                Some(' ') => "<spc>".to_string(),
                Some('"') => "\\\"".to_string(),
                Some(c) => c.to_string(),
                None => "eps".to_string(),
            };
            out.push_str(&format!(
                "  n{} -> n{} [label=\"{} ({:.2})\"];\n",
                arc.from,
                arc.to,
                sym_lbl,
                arc.total_cost()
            ));
        }
        out.push_str("}\n");
        out
    }
}
