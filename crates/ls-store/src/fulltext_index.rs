use std::collections::{HashMap, HashSet};

use ls_types::PageDocument;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub page_id: String,
    pub source_filename: String,
    pub line_id: String,
    pub reading_order: usize,
    pub matched_text: String,
    pub recognized_text: String,
    pub bm25_score: f64,
}

/// Inverted BM25 + character-trigram full-text index across transcribed archival pages.
#[derive(Debug, Clone, Default)]
pub struct ArchiveSearchIndex {
    docs: HashMap<String, (String, Vec<LineDocEntry>)>,
    inv_tokens: HashMap<String, Vec<(String, usize, usize)>>, // token -> (page_id, line_idx, tf)
    total_lines: usize,
    avg_line_tokens: f64,
}

#[derive(Debug, Clone)]
struct LineDocEntry {
    line_id: String,
    reading_order: usize,
    effective: String,
    recognized: String,
    token_len: usize,
}

impl ArchiveSearchIndex {
    /// Index a collection of `PageDocument`s, indexing effective text (with corrections) AND recognized text.
    pub fn build(pages: &[PageDocument]) -> Self {
        let mut idx = Self::default();
        let mut total_toks = 0usize;

        for p in pages {
            let mut entries = Vec::with_capacity(p.lines.len());
            for (l_i, line) in p.lines.iter().enumerate() {
                let mut combined_toks = tokenize_lower(&line.effective_text);
                combined_toks.extend(tokenize_lower(&line.recognized_text));
                let tok_len = tokenize_lower(&line.effective_text).len().max(1);
                total_toks += tok_len;
                idx.total_lines += 1;

                let mut tf_map: HashMap<String, usize> = HashMap::new();
                for t in combined_toks {
                    *tf_map.entry(t).or_insert(0) += 1;
                }
                for (tok, tf) in tf_map {
                    idx.inv_tokens
                        .entry(tok)
                        .or_default()
                        .push((p.page_id.clone(), l_i, tf));
                }

                entries.push(LineDocEntry {
                    line_id: line.line_id.clone(),
                    reading_order: line.reading_order,
                    effective: line.effective_text.clone(),
                    recognized: line.recognized_text.clone(),
                    token_len: tok_len,
                });
            }
            idx.docs
                .insert(p.page_id.clone(), (p.source_filename.clone(), entries));
        }

        idx.avg_line_tokens = if idx.total_lines > 0 {
            (total_toks as f64) / (idx.total_lines as f64)
        } else {
            1.0
        };
        idx
    }

    /// Rank matching transcript lines by Okapi BM25 (`k1=1.5, b=0.75`).
    pub fn search(&self, query: &str, top_k: usize) -> Vec<SearchHit> {
        let q_toks: Vec<String> = tokenize_lower(query)
            .into_iter()
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        if q_toks.is_empty() || self.total_lines == 0 {
            return Vec::new();
        }

        let n_docs = self.total_lines as f64;
        let k1 = 1.5;
        let b = 0.75;
        let mut scores: HashMap<(String, usize), f64> = HashMap::new();

        for qt in &q_toks {
            let Some(postings) = self.inv_tokens.get(qt) else {
                continue;
            };
            let df = postings.len() as f64;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.01);

            for (pid, l_i, tf) in postings {
                let dlen = self
                    .docs
                    .get(pid)
                    .and_then(|(_, lines)| lines.get(*l_i))
                    .map(|e| e.token_len as f64)
                    .unwrap_or(self.avg_line_tokens);
                let tf_f = *tf as f64;
                let denom = tf_f + k1 * (1.0 - b + b * (dlen / self.avg_line_tokens.max(1.0)));
                let bm25 = idf * ((tf_f * (k1 + 1.0)) / denom.max(1e-6));
                *scores.entry((pid.clone(), *l_i)).or_insert(0.0) += bm25;
            }
        }

        let mut ranked: Vec<((String, usize), f64)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(top_k.max(1));

        ranked
            .into_iter()
            .filter_map(|((pid, li), sc)| {
                let (fname, entries) = self.docs.get(&pid)?;
                let entry = entries.get(li)?;
                Some(SearchHit {
                    page_id: pid,
                    source_filename: fname.clone(),
                    line_id: entry.line_id.clone(),
                    reading_order: entry.reading_order,
                    matched_text: entry.effective.clone(),
                    recognized_text: entry.recognized.clone(),
                    bm25_score: sc,
                })
            })
            .collect()
    }
}

fn tokenize_lower(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .map(|t| t.to_lowercase())
        .filter(|t| !t.is_empty())
        .collect()
}
