use ls_infer::*;
use ls_geom::GrayBuffer;
use ls_types::ModelArchitecture;

#[test]
fn lru_logit_cache_and_width_bucketing_work() {
    let mut cache = LruLineLogitCache::new(16);
    let c1 = GrayBuffer::new(150, 48, 0.92);
    let k1 = LruLineLogitCache::key_for_crop(&c1, ModelArchitecture::ConvBiGruCtc, 303);
    assert!(cache.get(&k1).is_none());
    cache.insert(k1.clone(), vec![vec![0.5; 84]; 10]);
    assert!(cache.get(&k1).is_some());
    let st = cache.stats();
    assert_eq!(st.hits, 1);
    assert_eq!(st.misses, 1);

    let buckets = bucket_line_widths(&[110, 200, 390], 1024);
    assert_eq!(buckets, vec![(0, 128), (1, 256), (2, 512)]);
}
