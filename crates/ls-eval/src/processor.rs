use chrono::Utc;
use ls_decode::{decode_line_transcript, LexiconEngine};
use ls_geom::{dewarp_page, DewarpedPage, GrayBuffer};
use ls_infer::LoadedModel;
use ls_layout::{extract_normalized_line_crop, segment_page_layout};
use ls_store::sha256_bytes;
use ls_types::{
    Alphabet, ExclusionMask, LineScribeConfig, LineSegment, LsResult, ModelArchitecture,
    PageDocument, Point2D, WorklistStatus,
};
use uuid::Uuid;

pub struct PageProcessOptions {
    pub page_id: Option<String>,
    pub source_filename: String,
    pub writer_id: String,
    pub document_id: String,
    pub template_id: String,
    pub consented_for_active_learning: bool,
    pub explicit_quad: Option<[Point2D; 4]>,
    pub exclusion_masks: Vec<ExclusionMask>,
    pub user_dictionary: Vec<String>,
    pub glossary: Vec<String>,
}

impl Default for PageProcessOptions {
    fn default() -> Self {
        Self {
            page_id: None,
            source_filename: "page.png".into(),
            writer_id: "writer-unknown".into(),
            document_id: "doc-unknown".into(),
            template_id: "tmpl-unknown".into(),
            consented_for_active_learning: false,
            explicit_quad: None,
            exclusion_masks: vec![],
            user_dictionary: vec![],
            glossary: vec![],
        }
    }
}

/// Deterministic lightweight acoustic heuristic used ONLY when no trained .lsweights model
/// is supplied (e.g. geometry/layout-only unit tests). Real runs always supply LoadedModel.
fn fallback_projection_logits(crop: &GrayBuffer) -> Vec<Vec<f32>> {
    let alpha = Alphabet::english_latin();
    let vocab = alpha.vocab_size();
    let t_len = (crop.width / 4).max(4) as usize;
    let space_idx = alpha.index_of(' ').unwrap_or(1);
    let mut logits = Vec::with_capacity(t_len);
    for t in 0..t_len {
        let mut row = vec![-4.0f32; vocab];
        let mut ink = 0.0f32;
        for dx in 0..4 {
            let x = ((t * 4 + dx) as u32).min(crop.width.saturating_sub(1));
            for y in 0..crop.height {
                ink += 1.0 - crop.get(x, y);
            }
        }
        if ink < 1.5 {
            row[0] = 3.0;
            row[space_idx] = 0.5;
        } else {
            row[0] = 0.2;
            row[space_idx] = -2.0;
        }
        logits.push(row);
    }
    logits
}

/// Execute the full Line Scribe domain pipeline on an input image:
/// validate config -> dewarp & verify round-trip -> segment columns/margins/lines ->
/// extract line crops -> neural inference -> CTC lattice decoding & numeral guard.
pub fn process_page_image(
    raw_gray: &GrayBuffer,
    raw_image_bytes: &[u8],
    model: Option<&LoadedModel>,
    config: &LineScribeConfig,
    opts: PageProcessOptions,
) -> LsResult<(PageDocument, DewarpedPage)> {
    config.validate()?;
    let dewarped = dewarp_page(raw_gray, config, opts.explicit_quad)?;
    let page_id = opts.page_id.unwrap_or_else(|| format!("page-{}", Uuid::new_v4()));
    let layout = segment_page_layout(&page_id, &dewarped, &opts.exclusion_masks, config)?;
    let lexicon = LexiconEngine::new(&opts.user_dictionary, &opts.glossary);

    let (arch, seed, version, temp_opt) = if let Some(m) = model {
        (
            m.architecture(),
            m.seed(),
            format!("lsweights-{}", &m.archive.file_sha256[..10]),
            Some(m.temperature()),
        )
    } else {
        (ModelArchitecture::ConvBiGruCtc, 0, "heuristic-fallback".into(), None)
    };

    let mut transcripts = Vec::with_capacity(layout.lines.len());
    for seg in &layout.lines {
        if seg.excluded {
            continue;
        }
        let crop = extract_normalized_line_crop(
            &dewarped.line_suppressed_gray,
            seg,
            config.target_line_height,
        );
        let logits = if let Some(m) = model {
            m.forward_line_logits(&crop)?
        } else {
            fallback_projection_logits(&crop)
        };
        let tr = decode_line_transcript(
            seg,
            &logits,
            arch,
            seed,
            &version,
            temp_opt,
            &lexicon,
            &dewarped.transform_chain,
            config,
        );
        transcripts.push(tr);
    }

    let doc = PageDocument {
        page_id,
        source_filename: opts.source_filename,
        input_sha256: sha256_bytes(raw_image_bytes),
        writer_id: opts.writer_id,
        document_id: opts.document_id,
        template_id: opts.template_id,
        consented_for_active_learning: opts.consented_for_active_learning,
        original_width: raw_gray.width,
        original_height: raw_gray.height,
        dewarped_width: dewarped.normalized_gray.width,
        dewarped_height: dewarped.normalized_gray.height,
        status: WorklistStatus::Recognized,
        transform_chain: dewarped.transform_chain.clone(),
        round_trip_audit: dewarped.round_trip_audit.clone(),
        layout,
        lines: transcripts,
        revisions: Vec::new(),
        undo_cursor: 0,
        glossary: opts.glossary,
        last_error: None,
        updated_at: Utc::now().to_rfc3339(),
    };

    Ok((doc, dewarped))
}

/// Re-run decoding on a single line crop using an explicit LineSegment.
pub fn recognize_single_crop(
    crop: &GrayBuffer,
    seg: &LineSegment,
    model: &LoadedModel,
    lexicon: &LexiconEngine,
    config: &LineScribeConfig,
) -> LsResult<ls_types::LineTranscript> {
    let logits = model.forward_line_logits(crop)?;
    let chain = ls_types::TransformChain::identity(crop.width, crop.height);
    let version = format!("lsweights-{}", &model.archive.file_sha256[..10]);
    Ok(decode_line_transcript(
        seg,
        &logits,
        model.architecture(),
        model.seed(),
        &version,
        Some(model.temperature()),
        lexicon,
        &chain,
        config,
    ))
}
