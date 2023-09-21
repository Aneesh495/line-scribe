use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ErrorTaxonomyCounts {
    pub total_lines: usize,
    pub exact_lines: usize,
    pub insertions: usize,
    pub deletions: usize,
    pub substitutions: usize,
    pub case_only_errors: usize,
    pub digit_confusions: usize,
    pub punctuation_errors: usize,
    pub ligature_confusions: usize,
}

/// Classify character-level alignment differences into actionable handwriting error categories.
pub fn classify_error_taxonomy(pairs: &[(&str, &str)]) -> ErrorTaxonomyCounts {
    let mut counts = ErrorTaxonomyCounts {
        total_lines: pairs.len(),
        ..Default::default()
    };

    for &(gt, pred) in pairs {
        if gt == pred {
            counts.exact_lines += 1;
            continue;
        }
        if gt.eq_ignore_ascii_case(pred) {
            counts.case_only_errors += 1;
        }
        for lig in ["rn", "cl", "vv", "ii", "fi", "fl"] {
            if (gt.contains(lig) && !pred.contains(lig)) || (!gt.contains(lig) && pred.contains(lig)) {
                counts.ligature_confusions += 1;
            }
        }

        let gc: Vec<char> = gt.chars().collect();
        let pc: Vec<char> = pred.chars().collect();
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
        while i > 0 || j > 0 {
            if i > 0 && j > 0 {
                let sub = usize::from(gc[i - 1] != pc[j - 1]);
                if dp[i][j] == dp[i - 1][j - 1] + sub {
                    if sub == 1 {
                        counts.substitutions += 1;
                        if gc[i - 1].is_ascii_digit() || pc[j - 1].is_ascii_digit() {
                            counts.digit_confusions += 1;
                        }
                        if gc[i - 1].is_ascii_punctuation() || pc[j - 1].is_ascii_punctuation() {
                            counts.punctuation_errors += 1;
                        }
                    }
                    i -= 1;
                    j -= 1;
                    continue;
                }
            }
            if i > 0 && dp[i][j] == dp[i - 1][j] + 1 {
                counts.deletions += 1;
                if gc[i - 1].is_ascii_digit() {
                    counts.digit_confusions += 1;
                }
                i -= 1;
            } else if j > 0 {
                counts.insertions += 1;
                if pc[j - 1].is_ascii_digit() {
                    counts.digit_confusions += 1;
                }
                j -= 1;
            }
        }
    }
    counts
}
