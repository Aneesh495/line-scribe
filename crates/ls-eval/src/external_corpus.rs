use std::fs;
use std::path::Path;

use ls_types::{LineScribeError, LsResult};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalLineEntry {
    pub corpus_name: String,
    pub license_class: String,
    pub redistributable: bool,
    pub sample_id: String,
    pub writer_id: String,
    pub image_path: String,
    pub transcript: String,
}

/// Parse IAM-format `lines.txt` entries (`id status graylevel components x y w h transcript...`)
/// marking non-commercial external licensing metadata so non-redistributable datasets are
/// strictly isolated from GitHub release packages.
pub fn parse_iam_lines_index(
    lines_txt_path: &Path,
    images_root: &Path,
) -> LsResult<Vec<ExternalLineEntry>> {
    if !lines_txt_path.exists() {
        return Err(LineScribeError::invalid_input(format!(
            "IAM lines.txt not found: {}",
            lines_txt_path.display()
        )));
    }
    let content = fs::read_to_string(lines_txt_path)?;
    let mut entries = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.splitn(9, ' ').collect();
        if parts.len() < 9 {
            continue;
        }
        let id = parts[0];
        let status = parts[1];
        if status != "ok" {
            continue;
        }
        let transcript = parts[8].replace('|', " ");
        let form_parts: Vec<&str> = id.split('-').collect();
        let writer_id = if form_parts.len() >= 2 {
            format!("iam-form-{}", form_parts[0])
        } else {
            "iam-unknown".into()
        };
        let rel = if form_parts.len() >= 2 {
            format!("{}/{}-{}/{}.png", form_parts[0], form_parts[0], form_parts[1], id)
        } else {
            format!("{id}.png")
        };
        entries.push(ExternalLineEntry {
            corpus_name: "IAM-Handwriting-Database".into(),
            license_class: "non-commercial-research-only".into(),
            redistributable: false,
            sample_id: id.to_string(),
            writer_id,
            image_path: images_root.join(rel).display().to_string(),
            transcript,
        });
    }
    Ok(entries)
}
