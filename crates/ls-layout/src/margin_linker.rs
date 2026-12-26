use std::collections::{HashMap, HashSet};

use ls_types::{LineSegment, ReadingOrderEdge};

/// Verify that a reading-order edge list forms an acyclic DAG covering existing lines
/// with no self-loops or dangling line references.
pub fn validate_reading_order_dag(
    lines: &[LineSegment],
    edges: &[ReadingOrderEdge],
) -> Result<(), String> {
    let valid_ids: HashSet<&str> = lines.iter().map(|l| l.id.as_str()).collect();
    let mut adj: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut indeg: HashMap<&str, usize> = valid_ids.iter().map(|&id| (id, 0usize)).collect();

    for e in edges {
        if !valid_ids.contains(e.from_line_id.as_str()) {
            return Err(format!("edge references unknown source '{}'", e.from_line_id));
        }
        if !valid_ids.contains(e.to_line_id.as_str()) {
            return Err(format!("edge references unknown target '{}'", e.to_line_id));
        }
        if e.from_line_id == e.to_line_id {
            return Err(format!("self-loop on line '{}'", e.from_line_id));
        }
        adj.entry(e.from_line_id.as_str())
            .or_default()
            .push(e.to_line_id.as_str());
        *indeg.entry(e.to_line_id.as_str()).or_insert(0) += 1;
    }

    // Kahn's topological sort cycle check
    let mut queue: Vec<&str> = indeg
        .iter()
        .filter(|(_, &d)| d == 0)
        .map(|(&k, _)| k)
        .collect();
    let mut visited = 0usize;

    while let Some(node) = queue.pop() {
        visited += 1;
        if let Some(nbrs) = adj.get(node) {
            for &nxt in nbrs {
                if let Some(d) = indeg.get_mut(nxt) {
                    *d -= 1;
                    if *d == 0 {
                        queue.push(nxt);
                    }
                }
            }
        }
    }

    if visited != valid_ids.len() {
        return Err(format!(
            "reading-order graph contains cycle ({} visited != {} lines)",
            visited,
            valid_ids.len()
        ));
    }
    Ok(())
}
