use std::collections::{HashMap, HashSet};

use ls_types::{LineScribeError, LsResult};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IrNode {
    pub id: String,
    pub op: String,
    pub inputs: Vec<String>,
    pub out_shape: Vec<usize>,
    pub dtype_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryArenaPlan {
    pub total_logical_bytes: usize,
    pub reused_arena_bytes: usize,
    pub savings_ratio: f64,
    pub buffer_assignments: HashMap<String, usize>,
}

/// Directed acyclic Tensor IR graph validator & linear-scan scratch buffer allocator
/// maximizing tensor memory reuse during line-by-line handwriting inference.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TensorIrGraph {
    pub nodes: Vec<IrNode>,
}

impl TensorIrGraph {
    pub fn add_node(&mut self, node: IrNode) {
        self.nodes.push(node);
    }

    pub fn validate_topological(&self) -> LsResult<()> {
        let mut defined = HashSet::new();
        defined.insert("input".to_string());
        for n in &self.nodes {
            for inp in &n.inputs {
                if !defined.contains(inp) {
                    return Err(LineScribeError::invalid_config(format!(
                        "IR node '{}' consumes undefined tensor '{inp}' before topological definition",
                        n.id
                    )));
                }
            }
            if !defined.insert(n.id.clone()) {
                return Err(LineScribeError::invalid_config(format!(
                    "duplicate IR node id '{}'",
                    n.id
                )));
            }
        }
        Ok(())
    }

    /// Assign non-overlapping `(offset, size)` arena slots using greedy liveness intervals.
    pub fn plan_scratch_arena(&self) -> LsResult<MemoryArenaPlan> {
        self.validate_topological()?;
        let n = self.nodes.len();
        if n == 0 {
            return Ok(MemoryArenaPlan {
                total_logical_bytes: 0,
                reused_arena_bytes: 0,
                savings_ratio: 0.0,
                buffer_assignments: HashMap::new(),
            });
        }

        let mut last_use: HashMap<&str, usize> = HashMap::new();
        for (idx, node) in self.nodes.iter().enumerate() {
            last_use.insert(node.id.as_str(), idx);
            for inp in &node.inputs {
                if inp != "input" {
                    last_use.insert(inp.as_str(), idx);
                }
            }
        }

        let mut active_slots: Vec<(usize, usize, usize)> = Vec::new(); // (start, end_byte, dies_at)
        let mut assignments = HashMap::new();
        let mut total_logical = 0usize;
        let mut peak_bytes = 0usize;

        for (step, node) in self.nodes.iter().enumerate() {
            active_slots.retain(|&(_, _, dies)| dies >= step);
            let elems: usize = node.out_shape.iter().copied().product::<usize>().max(1);
            let bytes = ((elems * node.dtype_bytes.max(1)) + 63) / 64 * 64;
            total_logical += bytes;

            active_slots.sort_by_key(|s| s.0);
            let mut chosen_off = 0usize;
            for &(s, e, _) in &active_slots {
                if chosen_off + bytes <= s {
                    break;
                }
                if chosen_off < e {
                    chosen_off = e;
                }
            }
            let dies_at = *last_use.get(node.id.as_str()).unwrap_or(&step);
            active_slots.push((chosen_off, chosen_off + bytes, dies_at));
            peak_bytes = peak_bytes.max(chosen_off + bytes);
            assignments.insert(node.id.clone(), chosen_off);
        }

        let savings = if total_logical > 0 {
            1.0 - (peak_bytes as f64) / (total_logical as f64)
        } else {
            0.0
        };
        Ok(MemoryArenaPlan {
            total_logical_bytes: total_logical,
            reused_arena_bytes: peak_bytes,
            savings_ratio: savings.clamp(0.0, 1.0),
            buffer_assignments: assignments,
        })
    }
}
