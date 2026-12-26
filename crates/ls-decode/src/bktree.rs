use std::collections::HashMap;

/// Metric-space Burkhard-Keller tree for fast edit-distance lexicon lookup.
#[derive(Debug, Clone)]
struct BkNode {
    word: String,
    children: HashMap<usize, BkNode>,
}

impl BkNode {
    fn new(word: String) -> Self {
        Self {
            word,
            children: HashMap::new(),
        }
    }

    fn insert(&mut self, word: String) {
        let d = discrete_edit_distance(&self.word, &word);
        if d == 0 {
            return;
        }
        if let Some(child) = self.children.get_mut(&d) {
            child.insert(word);
        } else {
            self.children.insert(d, BkNode::new(word));
        }
    }

    fn query<'a>(&'a self, target: &str, max_dist: usize, out: &mut Vec<(&'a str, usize)>) {
        let d = discrete_edit_distance(&self.word, target);
        if d <= max_dist {
            out.push((&self.word, d));
        }
        let lo = d.saturating_sub(max_dist);
        let hi = d + max_dist;
        for (&edge_d, child) in &self.children {
            if edge_d >= lo && edge_d <= hi {
                child.query(target, max_dist, out);
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct BkTree {
    root: Option<BkNode>,
    len: usize,
}

impl BkTree {
    pub fn from_words<I: IntoIterator<Item = String>>(words: I) -> Self {
        let mut tree = Self::default();
        for w in words {
            tree.insert(w);
        }
        tree
    }

    pub fn insert(&mut self, word: String) {
        if word.is_empty() {
            return;
        }
        self.len += 1;
        match &mut self.root {
            Some(r) => r.insert(word),
            None => self.root = Some(BkNode::new(word)),
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn search(&self, target: &str, max_dist: usize) -> Vec<(&str, usize)> {
        let mut out = Vec::new();
        if let Some(r) = &self.root {
            r.query(target, max_dist, &mut out);
        }
        out.sort_by_key(|&(_, d)| d);
        out
    }
}

pub fn discrete_edit_distance(a: &str, b: &str) -> usize {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    if bc.is_empty() {
        return ac.len();
    }
    let mut prev: Vec<usize> = (0..=bc.len()).collect();
    for ca in ac {
        let mut curr = vec![0usize; bc.len() + 1];
        curr[0] = prev[0] + 1;
        for (j, &cb) in bc.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (curr[j] + 1).min(prev[j + 1] + 1).min(prev[j] + cost);
        }
        prev = curr;
    }
    prev[bc.len()]
}
