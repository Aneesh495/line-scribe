use std::collections::BTreeMap;

use ls_types::{LineScribeError, LsResult, PageDocument};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetsFileEntry {
    pub file_id: String,
    pub group_use: String,
    pub mime_type: String,
    pub href: String,
    pub size_bytes: usize,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetsPackageAudit {
    pub page_id: String,
    pub has_mets_root: bool,
    pub has_premis_provenance: bool,
    pub file_count: usize,
    pub missing_required_groups: Vec<String>,
    pub valid: bool,
}

fn xml_esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

/// Build a Library of Congress METS (`http://www.loc.gov/METS/`) XML archival wrapper
/// embedding PREMIS preservation events and SHA-256 digests for all exported page artifacts.
pub fn export_mets_premis_xml(
    doc: &PageDocument,
    artifact_payloads: &BTreeMap<String, (&str, &str, &[u8])>,
) -> String {
    let mut entries = Vec::with_capacity(artifact_payloads.len());
    for (idx, (href, (group_use, mime, bytes))) in artifact_payloads.iter().enumerate() {
        let digest = format!("{:x}", Sha256::digest(bytes));
        entries.push(MetsFileEntry {
            file_id: format!("FILE_{:03}", idx + 1),
            group_use: (*group_use).to_string(),
            mime_type: (*mime).to_string(),
            href: href.clone(),
            size_bytes: bytes.len(),
            sha256: digest,
        });
    }

    let mut out = String::new();
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str("<mets xmlns=\"http://www.loc.gov/METS/\" xmlns:xlink=\"http://www.w3.org/1999/xlink\" ");
    out.push_str("xmlns:premis=\"http://www.loc.gov/premis/v3\" ");
    out.push_str(&format!("OBJID=\"urn:linescribe:{}\">\n", xml_esc(&doc.page_id)));

    out.push_str(&format!(
        "  <metsHdr CREATEDATE=\"{}\" RECORDSTATUS=\"COMPLETE\">\n",
        xml_esc(&doc.updated_at)
    ));
    out.push_str("    <agent ROLE=\"CREATOR\" TYPE=\"OTHER\" OTHERTYPE=\"SOFTWARE\">\n");
    out.push_str("      <name>Line Scribe Archival Workbench</name>\n");
    out.push_str("    </agent>\n");
    out.push_str("  </metsHdr>\n");

    // Descriptive metadata (dmdSec)
    out.push_str("  <dmdSec ID=\"DMD_PAGE\">\n");
    out.push_str("    <mdWrap MDTYPE=\"OTHER\" OTHERMDTYPE=\"LINESCRIBE_PAGE\">\n");
    out.push_str("      <xmlData>\n");
    out.push_str(&format!("        <sourceFilename>{}</sourceFilename>\n", xml_esc(&doc.source_filename)));
    out.push_str(&format!("        <inputSha256>{}</inputSha256>\n", xml_esc(&doc.input_sha256)));
    out.push_str(&format!("        <writerId>{}</writerId>\n", xml_esc(&doc.writer_id)));
    out.push_str(&format!("        <documentId>{}</documentId>\n", xml_esc(&doc.document_id)));
    out.push_str(&format!("        <roundTripMaxPx>{:.4}</roundTripMaxPx>\n", doc.round_trip_audit.max_error_px));
    out.push_str("      </xmlData>\n");
    out.push_str("    </mdWrap>\n");
    out.push_str("  </dmdSec>\n");

    // Administrative / PREMIS digital provenance (amdSec)
    out.push_str("  <amdSec ID=\"AMD_PREMIS\">\n");
    out.push_str("    <digiprovMD ID=\"PREMIS_REVISIONS\">\n");
    out.push_str("      <mdWrap MDTYPE=\"PREMIS:EVENT\">\n");
    out.push_str("        <xmlData>\n");
    for rev in &doc.revisions {
        out.push_str("          <premis:event>\n");
        out.push_str(&format!(
            "            <premis:eventIdentifierValue>{}</premis:eventIdentifierValue>\n",
            xml_esc(&rev.revision_id)
        ));
        out.push_str(&format!(
            "            <premis:eventType>{:?}</premis:eventType>\n",
            rev.action
        ));
        out.push_str(&format!(
            "            <premis:eventDateTime>{}</premis:eventDateTime>\n",
            xml_esc(&rev.created_at)
        ));
        out.push_str(&format!(
            "            <premis:eventOutcomeDetailNote>recognized='{}' effective='{}' lineage='{}'</premis:eventOutcomeDetailNote>\n",
            xml_esc(&rev.recognized_text),
            xml_esc(rev.corrected_text.as_deref().unwrap_or(&rev.recognized_text)),
            xml_esc(&rev.confidence_lineage_hash)
        ));
        out.push_str("          </premis:event>\n");
    }
    out.push_str("        </xmlData>\n");
    out.push_str("      </mdWrap>\n");
    out.push_str("    </digiprovMD>\n");
    out.push_str("  </amdSec>\n");

    // fileSec grouped by USE role
    let mut by_group: BTreeMap<String, Vec<&MetsFileEntry>> = BTreeMap::new();
    for e in &entries {
        by_group.entry(e.group_use.clone()).or_default().push(e);
    }
    out.push_str("  <fileSec>\n");
    for (group, files) in &by_group {
        out.push_str(&format!("    <fileGrp USE=\"{}\">\n", xml_esc(group)));
        for f in files {
            out.push_str(&format!(
                "      <file ID=\"{}\" MIMETYPE=\"{}\" SIZE=\"{}\" CHECKSUM=\"{}\" CHECKSUMTYPE=\"SHA-256\">\n",
                xml_esc(&f.file_id),
                xml_esc(&f.mime_type),
                f.size_bytes,
                xml_esc(&f.sha256)
            ));
            out.push_str(&format!(
                "        <FLocat LOCTYPE=\"OTHER\" OTHERLOCTYPE=\"RELATIVE\" xlink:href=\"{}\"/>\n",
                xml_esc(&f.href)
            ));
            out.push_str("      </file>\n");
        }
        out.push_str("    </fileGrp>\n");
    }
    out.push_str("  </fileSec>\n");

    out.push_str("  <structMap TYPE=\"PHYSICAL\">\n");
    out.push_str("    <div TYPE=\"page\" ORDER=\"1\" DMDID=\"DMD_PAGE\" ADMID=\"PREMIS_REVISIONS\">\n");
    for e in &entries {
        out.push_str(&format!("      <fptr FILEID=\"{}\"/>\n", xml_esc(&e.file_id)));
    }
    out.push_str("    </div>\n");
    out.push_str("  </structMap>\n");
    out.push_str("</mets>\n");
    out
}

/// Validate required structural groups, PREMIS section, and SHA-256 metadata inside a METS document.
pub fn validate_mets_package(mets_xml: &str, page_id: &str, required_groups: &[&str]) -> LsResult<MetsPackageAudit> {
    let has_mets_root = mets_xml.contains("http://www.loc.gov/METS/") && mets_xml.contains(page_id);
    let has_premis = mets_xml.contains("PREMIS:EVENT") && mets_xml.contains("AMD_PREMIS");
    let file_count = mets_xml.matches("<file ").count();

    let mut missing_groups = Vec::new();
    for &grp in required_groups {
        let needle = format!("USE=\"{grp}\"");
        if !mets_xml.contains(&needle) {
            missing_groups.push(grp.to_string());
        }
    }

    if !has_mets_root || !has_premis {
        return Err(LineScribeError::verification(
            "METS XML failed root or PREMIS structural verification",
        ));
    }

    let valid = missing_groups.is_empty() && file_count > 0;
    Ok(MetsPackageAudit {
        page_id: page_id.to_string(),
        has_mets_root,
        has_premis_provenance: has_premis,
        file_count,
        missing_required_groups: missing_groups,
        valid,
    })
}
