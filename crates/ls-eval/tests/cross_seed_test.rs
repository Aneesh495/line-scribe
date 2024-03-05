use ls_eval::*;
use ls_types::ModelArchitecture;

#[test]
fn cross_seed_variance_decomposes_between_and_within_architectures() {
    let runs = vec![
        SeedRunSample { architecture: ModelArchitecture::ConvBiGruCtc, seed: 101, test_cer: 0.0557, test_wer: 0.263, digit_cer: 0.114, ece: 0.0014 },
        SeedRunSample { architecture: ModelArchitecture::ConvBiGruCtc, seed: 202, test_cer: 0.0013, test_wer: 0.0088, digit_cer: 0.0, ece: 0.0192 },
        SeedRunSample { architecture: ModelArchitecture::ConvBiGruCtc, seed: 303, test_cer: 0.0012, test_wer: 0.0081, digit_cer: 0.0025, ece: 0.0190 },
        SeedRunSample { architecture: ModelArchitecture::VitSeqCtc, seed: 101, test_cer: 0.0446, test_wer: 0.2761, digit_cer: 0.0128, ece: 0.0061 },
        SeedRunSample { architecture: ModelArchitecture::VitSeqCtc, seed: 202, test_cer: 0.1828, test_wer: 0.5676, digit_cer: 0.2595, ece: 0.0609 },
        SeedRunSample { architecture: ModelArchitecture::VitSeqCtc, seed: 303, test_cer: 0.0477, test_wer: 0.2920, digit_cer: 0.0107, ece: 0.0025 },
    ];
    let rep = analyze_cross_seed_variance(&runs);
    assert_eq!(rep.architectures.len(), 2);
    assert_eq!(rep.best_single_run_arch, ModelArchitecture::ConvBiGruCtc);
    assert_eq!(rep.best_single_run_seed, 303);
}
