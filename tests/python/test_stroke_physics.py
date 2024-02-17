from linescribe_ml.stroke_physics_eval import (
    measure_faded_contrast_snr,
    measure_slant_rendering_sweep,
)


def test_stroke_physics_slant_sweep_and_snr() -> None:
    sweep = measure_slant_rendering_sweep("Calabi ledger 104")
    assert len(sweep) == 4
    assert all(m.mean_ink_density > 0.01 for m in sweep)

    snr_clean = measure_faded_contrast_snr(ink_darkness=0.12, noise_std=0.01)
    snr_noisy = measure_faded_contrast_snr(ink_darkness=0.35, noise_std=0.05)
    assert snr_clean > snr_noisy + 6.0
