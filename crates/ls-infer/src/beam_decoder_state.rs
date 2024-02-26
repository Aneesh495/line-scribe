use std::collections::{HashMap, VecDeque};

use ls_geom::GrayBuffer;
use ls_types::ModelArchitecture;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct LineCacheKey {
    pub crop_hash_u64: u64,
    pub width: u32,
    pub architecture: ModelArchitecture,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceCacheStats {
    pub capacity: usize,
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub hit_rate: f64,
}

/// Bounded LRU cache storing computed CTC `[T][V]` logit tensors for identical normalized line crops,
/// avoiding redundant inference passes during incremental layout masks or UI inspection refreshes.
pub struct LruLineLogitCache {
    capacity: usize,
    map: HashMap<LineCacheKey, Vec<Vec<f32>>>,
    order: VecDeque<LineCacheKey>,
    hits: u64,
    misses: u64,
}

impl LruLineLogitCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(8),
            map: HashMap::new(),
            order: VecDeque::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub fn key_for_crop(
        crop: &GrayBuffer,
        architecture: ModelArchitecture,
        seed: u64,
    ) -> LineCacheKey {
        // Fast FNV-1a 64-bit hash over quantized byte pixels for deterministic crop lookup
        let mut h: u64 = 0xcbf29ce484222325;
        for &v in &crop.data {
            let b = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        LineCacheKey {
            crop_hash_u64: h,
            width: crop.width,
            architecture,
            seed,
        }
    }

    pub fn get(&mut self, key: &LineCacheKey) -> Option<&Vec<Vec<f32>>> {
        if self.map.contains_key(key) {
            self.hits += 1;
            self.order.retain(|k| k != key);
            self.order.push_back(key.clone());
            self.map.get(key)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, key: LineCacheKey, logits: Vec<Vec<f32>>) {
        if self.map.contains_key(&key) {
            self.order.retain(|k| k != &key);
        } else if self.map.len() >= self.capacity {
            if let Some(evicted) = self.order.pop_front() {
                self.map.remove(&evicted);
            }
        }
        self.order.push_back(key.clone());
        self.map.insert(key, logits);
    }

    pub fn stats(&self) -> InferenceCacheStats {
        let total = self.hits + self.misses;
        InferenceCacheStats {
            capacity: self.capacity,
            entries: self.map.len(),
            hits: self.hits,
            misses: self.misses,
            hit_rate: if total > 0 {
                (self.hits as f64) / (total as f64)
            } else {
                0.0
            },
        }
    }
}

/// Group heterogeneous-width line crops into bucketed width tiers `[128, 256, 384, 512, 768, 1024]`
/// minimizing wasted right-hand padding compute during multi-line page inference batches.
pub fn bucket_line_widths(widths: &[u32], max_bucket_w: u32) -> Vec<(usize, u32)> {
    let tiers = [128u32, 256, 384, 512, 768, 1024, max_bucket_w.max(1024)];
    widths
        .iter()
        .enumerate()
        .map(|(idx, &w)| {
            let bucket = tiers
                .iter()
                .copied()
                .find(|&t| w <= t)
                .unwrap_or(max_bucket_w.max(w));
            (idx, bucket)
        })
        .collect()
}
