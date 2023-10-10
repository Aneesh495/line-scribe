use ls_geom::GrayBuffer;
use ls_infer::LoadedModel;
use ls_types::ModelArchitecture;
use std::path::Path;

#[test]
fn load_trained_conv_and_vit_lsweights_if_present() {
    let conv_path = Path::new("../../models/trained/conv_bi_gru_ctc_seed303.lsweights");
    let vit_path = Path::new("../../models/trained/vit_seq_ctc_seed101.lsweights");
    if !conv_path.exists() || !vit_path.exists() {
        return;
    }

    let vocab = ls_types::Alphabet::english_latin().vocab_size();
    let crop = GrayBuffer::new(160, 48, 0.95);
    let m_conv = LoadedModel::load(conv_path).unwrap();
    assert_eq!(m_conv.architecture(), ModelArchitecture::ConvBiGruCtc);
    let logits_c = m_conv.forward_line_logits(&crop).unwrap();
    assert_eq!(logits_c.len(), 40);
    assert_eq!(logits_c[0].len(), vocab);

    let m_vit = LoadedModel::load(vit_path).unwrap();
    assert_eq!(m_vit.architecture(), ModelArchitecture::VitSeqCtc);
    let logits_v = m_vit.forward_line_logits(&crop).unwrap();
    assert_eq!(logits_v.len(), 40);
    assert_eq!(logits_v[0].len(), vocab);
}
