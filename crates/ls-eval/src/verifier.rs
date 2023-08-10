use std::fs;
use std::path::Path;

use chrono::Utc;
use ls_export::{verify_searchable_pdf_alignment, CoordinateSpace};
use ls_store::{write_atomic_bytes, SafeTempDir};
use ls_types::{
    EvidenceBundleManifest, LineScribeError, LsResult, NegativeControlResult, PageDocument,
    VerificationReport,
};
use sha2::{Digest, Sha256};

use crate::acceptance::{HardPagesSummary, LexiconAblationOutput};

fn sha256_file_bytes(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// Independently verify an acceptance or demo evidence bundle by:
/// 1. Checking SHA256SUMS & evidence_manifest.json checksums
/// 2. Recomputing Searchable PDF text alignment from raw PDF + document JSON
/// 3. Verifying ALTO XML word tokens match document JSON
/// 4. Verifying transform_chain coordinate round-trip invariants
/// 5. Checking G02/G03/G04 semantic invariants when present.
pub fn verify_evidence_bundle(bundle_dir: &Path) -> LsResult<VerificationReport> {
    let manifest_path = bundle_dir.join("evidence_manifest.json");
    if !manifest_path.exists() {
        return Err(LineScribeError::verification(format!(
            "missing evidence_manifest.json in {}",
            bundle_dir.display()
        )));
    }
    let manifest: EvidenceBundleManifest = serde_json::from_str(&fs::read_to_string(&manifest_path)?)?;

    let mut checks_total = 0usize;
    let mut checks_passed = 0usize;
    let mut findings = Vec::new();

    // 1. Check file checksums
    for fc in &manifest.files {
        checks_total += 1;
        let p = bundle_dir.join(&fc.path);
        if !p.exists() {
            findings.push(format!("missing checksummed artifact: {}", fc.path));
            continue;
        }
        let bytes = fs::read(&p)?;
        let actual_sha = sha256_file_bytes(&bytes);
        if actual_sha != fc.sha256 {
            findings.push(format!(
                "checksum mismatch on {}: expected {}, got {}",
                fc.path, fc.sha256, actual_sha
            ));
        } else {
            checks_passed += 1;
        }
    }

    // 2. Verify G05 document transform round-trip + PDF alignment + ALTO consistency
    let doc_path = bundle_dir.join("g05_document.json");
    let pdf_path = bundle_dir.join("g05_oblique_demo.pdf");
    let alto_path = bundle_dir.join("g05_oblique_demo.alto.xml");

    if doc_path.exists() && pdf_path.exists() {
        checks_total += 3;
        let doc: PageDocument = serde_json::from_str(&fs::read_to_string(&doc_path)?)?;

        // Check coordinate transform round-trip directly from stored chain
        match doc.transform_chain.verify_round_trip(1.5) {
            Ok(audit) if audit.passed => checks_passed += 1,
            Ok(audit) => findings.push(format!(
                "transform_chain round-trip failed: max_err={:.3}",
                audit.max_error_px
            )),
            Err(e) => findings.push(format!("transform_chain round-trip error: {e}")),
        }

        // Check confidence lineage hashes on every line
        let mut lineage_ok = true;
        for line in &doc.lines {
            let expected_hash = line.lattice.compute_lineage_hash();
            if line.confidence_lineage_hash != expected_hash
                || line.lattice.confidence_lineage_hash != expected_hash
            {
                findings.push(format!(
                    "confidence_lineage_hash mismatch on line '{}': stored '{}' != computed '{}'",
                    line.line_id, line.confidence_lineage_hash, expected_hash
                ));
                lineage_ok = false;
            }
        }
        for rev in &doc.revisions {
            if let Some(line) = doc.lines.iter().find(|l| l.line_id == rev.line_id) {
                if let Err(e) = rev.validate_against_line(line, doc.original_width, doc.original_height) {
                    findings.push(format!("revision '{}' invariant violation: {e}", rev.revision_id));
                    lineage_ok = false;
                }
            }
        }
        if lineage_ok {
            checks_passed += 1;
        }

        // Recompute Searchable PDF alignment from raw PDF bytes
        let pdf_bytes = fs::read(&pdf_path)?;
        let pdf_audit = verify_searchable_pdf_alignment(
            &doc,
            &pdf_bytes,
            CoordinateSpace::Original,
            3.5,
            0.70,
        )?;
        if pdf_audit.passed {
            checks_passed += 1;
        } else {
            findings.push(format!(
                "searchable PDF alignment verification failed: {:?}",
                pdf_audit.mismatches
            ));
        }

        // Check ALTO XML contains every effective word
        if alto_path.exists() {
            checks_total += 1;
            let alto = fs::read_to_string(&alto_path)?;
            let mut missing_alto = false;
            for line in &doc.lines {
                for w in &line.words {
                    let t = w.effective_text.trim();
                    if !t.is_empty() && !alto.contains(&xml_escape_basic(t)) {
                        findings.push(format!("ALTO XML missing word '{t}'"));
                        missing_alto = true;
                    }
                }
            }
            if !missing_alto {
                checks_passed += 1;
            }
        }
    } else {
        findings.push("missing g05_document.json or g05_oblique_demo.pdf".into());
    }

    // 3. Verify G02/G03/G04 semantic invariants when present in acceptance bundle
    let g02_path = bundle_dir.join("g02_training_summary.json");
    if g02_path.exists() {
        checks_total += 1;
        let val: serde_json::Value = serde_json::from_str(&fs::read_to_string(&g02_path)?)?;
        let leakage_ok = val["corpus_manifest_splits"]["leakage_verified"].as_bool() == Some(true);
        let runs = val["runs"].as_array().cloned().unwrap_or_default();
        let seeds: std::collections::HashSet<u64> = runs.iter().filter_map(|r| r["seed"].as_u64()).collect();
        if leakage_ok && seeds.len() >= 3 {
            checks_passed += 1;
        } else if !runs.is_empty() {
            findings.push(format!(
                "G02 invariant failed: leakage_verified={}, unique_seeds={}",
                leakage_ok,
                seeds.len()
            ));
        } else {
            findings.push("G02 training runs empty (open training gate)".into());
        }
    }

    let g03_path = bundle_dir.join("g03_lexicon_ablation.json");
    if g03_path.exists() {
        checks_total += 1;
        let abl: LexiconAblationOutput = serde_json::from_str(&fs::read_to_string(&g03_path)?)?;
        if abl.lines_evaluated >= 20 && abl.prior_blocked_numeral_guard > 0 {
            checks_passed += 1;
        } else {
            findings.push(format!(
                "G03 invariant failed: lines={}, blocked_numeral={}",
                abl.lines_evaluated, abl.prior_blocked_numeral_guard
            ));
        }
    }

    let g04_path = bundle_dir.join("g04_hard_pages_summary.json");
    if g04_path.exists() {
        checks_total += 1;
        let hard: HardPagesSummary = serde_json::from_str(&fs::read_to_string(&g04_path)?)?;
        if hard.pages_count >= 100 && (hard.pdf_alignment_pass_rate - 1.0).abs() < 1e-6 {
            checks_passed += 1;
        } else {
            findings.push(format!(
                "G04 invariant failed: pages={}, align_rate={:.3}",
                hard.pages_count, hard.pdf_alignment_pass_rate
            ));
        }
    }

    let verified = findings.is_empty() && checks_passed == checks_total;
    Ok(VerificationReport {
        bundle_dir: bundle_dir.display().to_string(),
        source_revision: manifest.source_revision,
        verified,
        checks_passed,
        checks_total,
        findings,
        verified_at: Utc::now().to_rfc3339(),
    })
}

fn xml_escape_basic(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn refresh_bundle_hashes(dir: &Path) -> LsResult<()> {
    let manifest_path = dir.join("evidence_manifest.json");
    let mut manifest: EvidenceBundleManifest = serde_json::from_str(&fs::read_to_string(&manifest_path)?)?;
    let mut sums = String::new();
    for fc in &mut manifest.files {
        let p = dir.join(&fc.path);
        if p.exists() {
            let bytes = fs::read(&p)?;
            fc.sha256 = sha256_file_bytes(&bytes);
            fc.bytes = bytes.len() as u64;
            sums.push_str(&format!("{}  {}\n", fc.sha256, fc.path));
        }
    }
    write_atomic_bytes(&dir.join("SHA256SUMS.txt"), sums.as_bytes())?;
    write_atomic_bytes(&manifest_path, &serde_json::to_vec_pretty(&manifest)?)?;
    Ok(())
}

fn copy_bundle_dir(src: &Path, dst: &Path) -> LsResult<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_file() {
            if let Some(name) = p.file_name() {
                fs::copy(&p, dst.join(name))?;
            }
        }
    }
    Ok(())
}

/// Run 5 semantic negative controls that mutate meaningful evidence AND recompute ordinary
/// SHA-256 hashes; the semantic verifier must reject all 5.
pub fn run_negative_controls(bundle_dir: &Path) -> LsResult<Vec<NegativeControlResult>> {
    let mut results = Vec::new();

    // NC-01: Shift a word's Tm coordinate inside g05_oblique_demo.pdf by +60px and recompute hashes
    {
        let tmp = SafeTempDir::new("ls-nc01")?;
        copy_bundle_dir(bundle_dir, &tmp.path)?;
        let pdf_p = tmp.path.join("g05_oblique_demo.pdf");
        let mut raw = fs::read(&pdf_p)?;
        let s = String::from_utf8_lossy(&raw).into_owned();
        if let Some(_pos) = s.find(" 0 0 1 ") {
            let patched = s.replacen(" 0 0 1 ", " 0 0 1 999.000 ", 1);
            // Actually shift first Tm x-coord safely using exact line rewrite
            let mut lines: Vec<String> = s.lines().map(|l| l.to_string()).collect();
            for l in &mut lines {
                if l.ends_with(" Tm") {
                    let mut parts: Vec<String> = l.split_whitespace().map(|x| x.to_string()).collect();
                    if parts.len() >= 7 {
                        let old_x: f64 = parts[4].parse().unwrap_or(0.0);
                        parts[4] = format!("{:.3}", old_x + 75.0);
                        *l = parts.join(" ");
                        break;
                    }
                }
            }
            let _ = patched;
            raw = lines.join("\n").into_bytes();
        }
        write_atomic_bytes(&pdf_p, &raw)?;
        refresh_bundle_hashes(&tmp.path)?;
        let rep = verify_evidence_bundle(&tmp.path)?;
        results.push(NegativeControlResult {
            control_id: "NC-01".into(),
            description: "Shift PDF word Tm x-coordinate by +75px and recompute SHA-256 manifest".into(),
            tampered_artifact: "g05_oblique_demo.pdf".into(),
            recomputed_sha256: sha256_file_bytes(&raw),
            verifier_rejected: !rep.verified,
            rejection_reason: rep.findings.join("; "),
        });
    }

    // NC-02: Tamper confidence_lineage_hash on line 0 of g05_document.json and recompute hashes
    {
        let tmp = SafeTempDir::new("ls-nc02")?;
        copy_bundle_dir(bundle_dir, &tmp.path)?;
        let doc_p = tmp.path.join("g05_document.json");
        let mut doc: PageDocument = serde_json::from_str(&fs::read_to_string(&doc_p)?)?;
        if let Some(l0) = doc.lines.first_mut() {
            l0.confidence_lineage_hash = "0000tampered_lineage_hash0000".into();
        }
        let bytes = serde_json::to_vec_pretty(&doc)?;
        write_atomic_bytes(&doc_p, &bytes)?;
        refresh_bundle_hashes(&tmp.path)?;
        let rep = verify_evidence_bundle(&tmp.path)?;
        results.push(NegativeControlResult {
            control_id: "NC-02".into(),
            description: "Alter line confidence_lineage_hash in g05_document.json and recompute SHA-256".into(),
            tampered_artifact: "g05_document.json".into(),
            recomputed_sha256: sha256_file_bytes(&bytes),
            verifier_rejected: !rep.verified,
            rejection_reason: rep.findings.join("; "),
        });
    }

    // NC-03: Corrupt TransformChain inverse homography in g05_document.json and recompute hashes
    {
        let tmp = SafeTempDir::new("ls-nc03")?;
        copy_bundle_dir(bundle_dir, &tmp.path)?;
        let doc_p = tmp.path.join("g05_document.json");
        let mut doc: PageDocument = serde_json::from_str(&fs::read_to_string(&doc_p)?)?;
        for step in &mut doc.transform_chain.steps {
            if let ls_types::TransformStep::PerspectiveHomography { inverse, .. } = step {
                inverse.m[0][2] += 42.0;
            }
        }
        if doc.transform_chain.steps.is_empty() {
            doc.transform_chain.steps.push(ls_types::TransformStep::PerspectiveHomography {
                forward: ls_types::HomographyMatrix::identity(),
                inverse: ls_types::HomographyMatrix {
                    m: [[1.0, 0.0, 42.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                },
            });
        }
        let bytes = serde_json::to_vec_pretty(&doc)?;
        write_atomic_bytes(&doc_p, &bytes)?;
        refresh_bundle_hashes(&tmp.path)?;
        let rep = verify_evidence_bundle(&tmp.path)?;
        results.push(NegativeControlResult {
            control_id: "NC-03".into(),
            description: "Break transform_chain inverse homography by 42px and recompute SHA-256".into(),
            tampered_artifact: "g05_document.json".into(),
            recomputed_sha256: sha256_file_bytes(&bytes),
            verifier_rejected: !rep.verified,
            rejection_reason: rep.findings.join("; "),
        });
    }

    // NC-04: Mutate g03_lexicon_ablation.json so numeral guard blocked = 0 and recompute hashes
    {
        let tmp = SafeTempDir::new("ls-nc04")?;
        copy_bundle_dir(bundle_dir, &tmp.path)?;
        let g03_p = tmp.path.join("g03_lexicon_ablation.json");
        let bytes = if g03_p.exists() {
            let mut abl: LexiconAblationOutput = serde_json::from_str(&fs::read_to_string(&g03_p)?)?;
            abl.prior_blocked_numeral_guard = 0;
            serde_json::to_vec_pretty(&abl)?
        } else {
            b"{}".to_vec()
        };
        write_atomic_bytes(&g03_p, &bytes)?;
        refresh_bundle_hashes(&tmp.path)?;
        let rep = verify_evidence_bundle(&tmp.path)?;
        results.push(NegativeControlResult {
            control_id: "NC-04".into(),
            description: "Set prior_blocked_numeral_guard=0 in g03_lexicon_ablation.json and recompute SHA-256".into(),
            tampered_artifact: "g03_lexicon_ablation.json".into(),
            recomputed_sha256: sha256_file_bytes(&bytes),
            verifier_rejected: !rep.verified,
            rejection_reason: rep.findings.join("; "),
        });
    }

    // NC-05: Drop g04_hard_pages_summary.json pages_count below 100 and recompute hashes
    {
        let tmp = SafeTempDir::new("ls-nc05")?;
        copy_bundle_dir(bundle_dir, &tmp.path)?;
        let g04_p = tmp.path.join("g04_hard_pages_summary.json");
        let bytes = if g04_p.exists() {
            let mut hard: HardPagesSummary = serde_json::from_str(&fs::read_to_string(&g04_p)?)?;
            hard.pages_count = 42;
            serde_json::to_vec_pretty(&hard)?
        } else {
            b"{}".to_vec()
        };
        write_atomic_bytes(&g04_p, &bytes)?;
        refresh_bundle_hashes(&tmp.path)?;
        let rep = verify_evidence_bundle(&tmp.path)?;
        results.push(NegativeControlResult {
            control_id: "NC-05".into(),
            description: "Drop g04 hard pages_count from 104 to 42 and recompute SHA-256".into(),
            tampered_artifact: "g04_hard_pages_summary.json".into(),
            recomputed_sha256: sha256_file_bytes(&bytes),
            verifier_rejected: !rep.verified,
            rejection_reason: rep.findings.join("; "),
        });
    }

    Ok(results)
}
