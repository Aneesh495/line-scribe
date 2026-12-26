use serde::{Deserialize, Serialize};

/// Canonical English Latin CTC alphabet shared verbatim between PyTorch training and Rust inference.
/// Index 0 is reserved exclusively for the CTC blank token.
pub const CTC_BLANK_IDX: usize = 0;

/// Ordered character list starting at index 1 (index 0 is CTC blank).
pub const ALPHABET_CHARS: &str =
    " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,;:'\"!?()-/+&%$#@*=";

/// Ambiguous visual character confusion pairs encountered in cursive and mixed handwriting.
pub const AMBIGUOUS_CHAR_PAIRS: &[(&str, &str)] = &[
    ("0", "O"),
    ("1", "l"),
    ("1", "I"),
    ("l", "I"),
    ("5", "S"),
    ("2", "Z"),
    ("8", "B"),
    ("6", "G"),
    ("rn", "m"),
    ("cl", "d"),
    ("vv", "w"),
    ("ii", "u"),
    ("fi", "fl"),
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Alphabet {
    pub chars: Vec<char>,
}

impl Default for Alphabet {
    fn default() -> Self {
        Self::english_latin()
    }
}

impl Alphabet {
    pub fn english_latin() -> Self {
        Self {
            chars: ALPHABET_CHARS.chars().collect(),
        }
    }

    /// Total vocabulary size including CTC blank at index 0.
    pub fn vocab_size(&self) -> usize {
        self.chars.len() + 1
    }

    pub fn index_of(&self, ch: char) -> Option<usize> {
        self.chars.iter().position(|&c| c == ch).map(|i| i + 1)
    }

    pub fn char_at(&self, idx: usize) -> Option<char> {
        if idx == CTC_BLANK_IDX {
            None
        } else {
            self.chars.get(idx - 1).copied()
        }
    }

    pub fn encode_text(&self, text: &str) -> Vec<usize> {
        text.chars().filter_map(|c| self.index_of(c)).collect()
    }

    pub fn decode_ctc_indices(&self, indices: &[usize]) -> String {
        let mut out = String::new();
        let mut prev = CTC_BLANK_IDX;
        for &idx in indices {
            if idx != CTC_BLANK_IDX && idx != prev {
                if let Some(ch) = self.char_at(idx) {
                    out.push(ch);
                }
            }
            prev = idx;
        }
        out
    }

    pub fn is_supported_char(ch: char) -> bool {
        ALPHABET_CHARS.contains(ch)
    }
}

/// Script gate classification enforcing explicit script boundaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScriptCode {
    LatinEnglish,
    Cyrillic,
    Greek,
    Arabic,
    Devanagari,
    Cjk,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScriptGateStatus {
    Active,
    GatedPendingCorpus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScriptGatePolicy {
    pub script: ScriptCode,
    pub status: ScriptGateStatus,
    pub gate_id: String,
    pub rationale: String,
}

pub fn default_script_gates() -> Vec<ScriptGatePolicy> {
    vec![
        ScriptGatePolicy {
            script: ScriptCode::LatinEnglish,
            status: ScriptGateStatus::Active,
            gate_id: "G-SCRIPT-EN-LATIN".to_string(),
            rationale: "Primary supported script with random-init trained models and double-annotated test suite.".to_string(),
        },
        ScriptGatePolicy {
            script: ScriptCode::Cyrillic,
            status: ScriptGateStatus::GatedPendingCorpus,
            gate_id: "G-SCRIPT-CYRILLIC".to_string(),
            rationale: "Independent corpus, writer-disjoint split, and unicode CTC vocabulary required before activation.".to_string(),
        },
        ScriptGatePolicy {
            script: ScriptCode::Greek,
            status: ScriptGateStatus::GatedPendingCorpus,
            gate_id: "G-SCRIPT-GREEK".to_string(),
            rationale: "Independent corpus and polytonic/monotonic diacritic alignment gate required.".to_string(),
        },
        ScriptGatePolicy {
            script: ScriptCode::Arabic,
            status: ScriptGateStatus::GatedPendingCorpus,
            gate_id: "G-SCRIPT-ARABIC".to_string(),
            rationale: "RTL reading-order graph and contextual glyph-shaping lattice gate required.".to_string(),
        },
        ScriptGatePolicy {
            script: ScriptCode::Devanagari,
            status: ScriptGateStatus::GatedPendingCorpus,
            gate_id: "G-SCRIPT-DEVANAGARI".to_string(),
            rationale: "Shirorekha headline segmentation and akshara ligature gate required.".to_string(),
        },
        ScriptGatePolicy {
            script: ScriptCode::Cjk,
            status: ScriptGateStatus::GatedPendingCorpus,
            gate_id: "G-SCRIPT-CJK".to_string(),
            rationale: "Large-vocabulary CJK recognizer and vertical/horizontal reading-order gate required.".to_string(),
        },
    ]
}

/// Detect whether input text contains non-Latin scripts so gated scripts are flagged cleanly.
pub fn detect_script_from_text(text: &str) -> ScriptCode {
    let mut latin = 0usize;
    for ch in text.chars() {
        let code = ch as u32;
        if (0x0400..=0x04FF).contains(&code) {
            return ScriptCode::Cyrillic;
        }
        if (0x0370..=0x03FF).contains(&code) {
            return ScriptCode::Greek;
        }
        if (0x0600..=0x06FF).contains(&code) {
            return ScriptCode::Arabic;
        }
        if (0x0900..=0x097F).contains(&code) {
            return ScriptCode::Devanagari;
        }
        if (0x4E00..=0x9FFF).contains(&code) || (0x3040..=0x30FF).contains(&code) {
            return ScriptCode::Cjk;
        }
        if ch.is_ascii_alphanumeric() {
            latin += 1;
        }
    }
    if latin > 0 {
        ScriptCode::LatinEnglish
    } else {
        ScriptCode::Unknown
    }
}
