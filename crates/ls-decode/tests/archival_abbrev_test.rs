use ls_decode::*;

#[test]
fn archival_abbreviations_roman_numerals_and_folios_respect_guards() {
    assert_eq!(parse_roman_numeral("MCMXLII"), Some(1942));
    assert_eq!(parse_roman_numeral("XIV"), Some(14));
    assert_eq!(parse_roman_numeral("IIV"), None);
    assert_eq!(format_roman_numeral(1999).as_deref(), Some("MCMXCIX"));

    let sorted = sort_folio_citations(&[
        "12v".into(),
        "fol. 14r".into(),
        "12r".into(),
        "p. ix".into(),
        "p. 10".into(),
    ]);
    assert_eq!(sorted, vec!["p. ix", "p. 10", "12r", "12v", "fol. 14r"]);

    let tokens: Vec<String> = vec![
        "MS.", "104,", "fol.", "12v", "cf.", "A-42", "ca.", "1942", "Sec.", "notes",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let glossary = vec!["A-42".into()];

    // Expansion disabled: advisory metadata only
    let adv = analyze_archival_abbreviations(&tokens, &glossary, false);
    assert_eq!(adv.expansions_applied, 0);
    assert!(adv.abbreviations_detected >= 3);
    assert_eq!(adv.resolved_tokens[5].normalized_token, "A-42");

    // Expansion enabled: expands safe abbreviations with valid context, leaves 'Sec.' before 'notes' unexpanded, and preserves numerals/glossary
    let exp = analyze_archival_abbreviations(&tokens, &glossary, true);
    assert_eq!(exp.resolved_tokens[0].normalized_token, "manuscript");
    assert_eq!(exp.resolved_tokens[2].normalized_token, "folio");
    assert_eq!(exp.resolved_tokens[5].normalized_token, "A-42");
    assert_eq!(exp.resolved_tokens[7].normalized_token, "1942");
    assert_eq!(exp.resolved_tokens[8].normalized_token, "Sec.");
}
