use std::collections::HashMap;

/// Prefix Trie / finite-state lexical constraint index supporting O(1) character
/// prefix checks and beam pruning during CTC lattice decoding.
#[derive(Debug, Clone, Default)]
pub struct LexiconTrieNode {
    pub children: HashMap<char, LexiconTrieNode>,
    pub is_terminal: bool,
    pub unigram_log_prior: f32,
}

#[derive(Debug, Clone, Default)]
pub struct LexiconTrie {
    pub root: LexiconTrieNode,
    pub word_count: usize,
}

impl LexiconTrie {
    pub fn insert(&mut self, word: &str, log_prior: f32) {
        if word.is_empty() {
            return;
        }
        let mut node = &mut self.root;
        for ch in word.chars() {
            node = node.children.entry(ch).or_default();
        }
        if !node.is_terminal {
            self.word_count += 1;
        }
        node.is_terminal = true;
        node.unigram_log_prior = log_prior;
    }

    pub fn from_words<'a, I: IntoIterator<Item = &'a str>>(words: I) -> Self {
        let mut trie = Self::default();
        for w in words {
            trie.insert(w, -2.5);
        }
        trie
    }

    pub fn lookup_prefix(&self, prefix: &str) -> Option<&LexiconTrieNode> {
        let mut node = &self.root;
        for ch in prefix.chars() {
            node = node.children.get(&ch)?;
        }
        Some(node)
    }

    pub fn contains_exact(&self, word: &str) -> bool {
        self.lookup_prefix(word).is_some_and(|n| n.is_terminal)
    }

    /// Collect all valid dictionary completions starting with `prefix` up to `limit`.
    pub fn completions(&self, prefix: &str, limit: usize) -> Vec<String> {
        let Some(start) = self.lookup_prefix(prefix) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let mut cur = prefix.to_string();
        Self::dfs(start, &mut cur, limit, &mut out);
        out
    }

    fn dfs(node: &LexiconTrieNode, buf: &mut String, limit: usize, out: &mut Vec<String>) {
        if out.len() >= limit {
            return;
        }
        if node.is_terminal {
            out.push(buf.clone());
        }
        let mut keys: Vec<char> = node.children.keys().copied().collect();
        keys.sort_unstable();
        for ch in keys {
            if out.len() >= limit {
                break;
            }
            buf.push(ch);
            Self::dfs(&node.children[&ch], buf, limit, out);
            buf.pop();
        }
    }
}
