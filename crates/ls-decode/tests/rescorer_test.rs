use ls_decode::*;

#[test]
fn joint_lm_trie_rescorer_ranks_valid_archival_phrase_higher() {
    let lm = CharNgramLm::archival_default();
    let trie = LexiconTrie::from_words(["archive", "ledger", "willow", "modern", "notes"]);
    let hyps = vec![
        ("arcluve ledgr".to_string(), -2.0f32),
        ("archive ledger".to_string(), -1.5f32),
    ];
    let ranked = rescore_beam_hypotheses_joint(&hyps, &lm, &trie, &[], 0.4);
    assert_eq!(ranked[0].text, "archive ledger");
}
