use ls_types::CalibrationBin;

/// Compute Expected Calibration Error (ECE) over `num_bins` confidence buckets.
pub fn compute_ece(confidences: &[f32], accuracies: &[f32], num_bins: usize) -> (f64, Vec<CalibrationBin>) {
    let n = confidences.len().min(accuracies.len());
    let mut bins = Vec::with_capacity(num_bins);
    if n == 0 {
        return (0.0, bins);
    }

    let mut ece = 0.0f64;
    for b in 0..num_bins {
        let lower = (b as f32) / (num_bins as f32);
        let upper = ((b + 1) as f32) / (num_bins as f32);
        let mut sum_c = 0.0f32;
        let mut sum_a = 0.0f32;
        let mut count = 0usize;

        for i in 0..n {
            let c = confidences[i].clamp(0.0, 1.0);
            let in_bin = if b + 1 == num_bins {
                c >= lower && c <= upper
            } else {
                c >= lower && c < upper
            };
            if in_bin {
                sum_c += c;
                sum_a += accuracies[i].clamp(0.0, 1.0);
                count += 1;
            }
        }
        if count == 0 {
            bins.push(CalibrationBin {
                bin_index: b,
                lower,
                upper,
                count: 0,
                avg_confidence: 0.0,
                empirical_accuracy: 0.0,
            });
        } else {
            let avg_c = sum_c / (count as f32);
            let emp_a = sum_a / (count as f32);
            ece += ((count as f64) / (n as f64)) * ((avg_c - emp_a).abs() as f64);
            bins.push(CalibrationBin {
                bin_index: b,
                lower,
                upper,
                count,
                avg_confidence: avg_c,
                empirical_accuracy: emp_a,
            });
        }
    }
    (ece, bins)
}

/// Levenshtein edit distance over character slices.
pub fn char_edit_distance(a: &str, b: &str) -> usize {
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

/// Word-level edit distance.
pub fn word_edit_distance(a: &str, b: &str) -> usize {
    let aw: Vec<&str> = a.split_whitespace().collect();
    let bw: Vec<&str> = b.split_whitespace().collect();
    if bw.is_empty() {
        return aw.len();
    }
    let mut prev: Vec<usize> = (0..=bw.len()).collect();
    for wa in aw {
        let mut curr = vec![0usize; bw.len() + 1];
        curr[0] = prev[0] + 1;
        for (j, &wb) in bw.iter().enumerate() {
            let cost = usize::from(wa != wb);
            curr[j + 1] = (curr[j] + 1).min(prev[j + 1] + 1).min(prev[j] + cost);
        }
        prev = curr;
    }
    prev[bw.len()]
}
