use std::collections::HashMap;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfusionPairStat {
    pub expected: char,
    pub predicted: char,
    pub count: usize,
}

/// Empirical character alignment & confusion tracker for evaluating cursive ligatures
/// (`rn/m`, `cl/d`, `vv/w`) and numeral-letter lookalikes (`0/O`, `1/l`, `5/S`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CharConfusionTracker {
    pub counts: HashMap<(char, char), usize>,
    pub total_chars: usize,
    pub exact_matches: usize,
}

impl CharConfusionTracker {
    pub fn record_aligned_pair(&mut self, expected: char, predicted: char) {
        self.total_chars += 1;
        if expected == predicted {
            self.exact_matches += 1;
        } else {
            *self.counts.entry((expected, predicted)).or_insert(0) += 1;
        }
    }

    pub fn record_sequence_pair(&mut self, gt: &str, pred: &str) {
        let gc: Vec<char> = gt.chars().collect();
        let pc: Vec<char> = pred.chars().collect();
        // Levenshtein backtrace alignment
        let m = gc.len();
        let n = pc.len();
        let mut dp = vec![vec![0usize; n + 1]; m + 1];
        for i in 0..=m {
            dp[i][0] = i;
        }
        for j in 0..=n {
            dp[0][j] = j;
        }
        for i in 1..=m {
            for j in 1..=n {
                let sub = usize::from(gc[i - 1] != pc[j - 1]);
                dp[i][j] = (dp[i - 1][j] + 1)
                    .min(dp[i][j - 1] + 1)
                    .min(dp[i - 1][j - 1] + sub);
            }
        }
        let mut i = m;
        let mut j = n;
        while i > 0 && j > 0 {
            let sub = usize::from(gc[i - 1] != pc[j - 1]);
            if dp[i][j] == dp[i - 1][j - 1] + sub {
                self.record_aligned_pair(gc[i - 1], pc[j - 1]);
                i -= 1;
                j -= 1;
            } else if dp[i][j] == dp[i - 1][j] + 1 {
                self.record_aligned_pair(gc[i - 1], '\u{2400}'); // deletion
                i -= 1;
            } else {
                self.record_aligned_pair('\u{2400}', pc[j - 1]); // insertion
                j -= 1;
            }
        }
    }

    pub fn top_confusions(&self, limit: usize) -> Vec<ConfusionPairStat> {
        let mut pairs: Vec<ConfusionPairStat> = self
            .counts
            .iter()
            .map(|(&(e, p), &c)| ConfusionPairStat {
                expected: e,
                predicted: p,
                count: c,
            })
            .collect();
        pairs.sort_by(|a, b| b.count.cmp(&a.count));
        pairs.truncate(limit);
        pairs
    }
}
