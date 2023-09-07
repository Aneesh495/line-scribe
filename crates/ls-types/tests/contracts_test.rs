use ls_types::*;

#[test]
fn capability_descriptor_and_versioned_envelope_validate() {
    let cap = CapabilityDescriptor::current();
    assert_eq!(cap.schema_version, CURRENT_CONFIG_VERSION);
    assert!(cap.supported_exports.contains(&"searchable_pdf_1_4".to_string()));
    assert!(cap.supported_exports.contains(&"alto_v4_xml".to_string()));

    let mut env = VersionedEnvelope::new("config", LineScribeConfig::default());
    assert!(env.validate_version().is_ok());
    env.schema_version = 42;
    assert_eq!(env.validate_version().unwrap_err().code(), ErrorCode::InvalidConfig);

    let raw = serde_json::to_string(&LineScribeConfig::default()).unwrap();
    assert!(parse_and_validate_config_json(&raw).is_ok());
}
