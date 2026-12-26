# Performance Methods and Resource Bounds

## 1. Explicit Bounded Defaults (`ResourceBounds`)
Defined in [config.rs](../crates/ls-types/src/config.rs):
- `max_image_bytes`: `50,000,000` bytes
- `max_image_width`: `8192` px
- `max_image_height`: `8192` px
- `max_batch_pages`: `500` pages per batch worklist
- `max_lines_per_page`: `256` segmented lines per page
- `max_memory_mb`: `4096` MB
- `max_runtime_seconds`: `1800` s
- `storage_cap_bytes`: `5,000,000,000` bytes (5 GB project cap; total Mac disk usage kept under 400 GB)

## 2. Algorithmic Complexity and Parallelism
- Illumination background estimation (`box_blur`) uses separable 1D prefix sums in `O(W * H)` time independent of blur radius.
- Sauvola adaptive thresholding (`sauvola_binarize`) uses 2D integral images in `O(W * H)` time.
- Line seam carving runs Viterbi DP over 4-pixel horizontal blocks with bounded `[-2, +2]` vertical step transitions.
- Multi-page evaluation (`run_hard_pages_campaign`) parallelizes across CPU cores via `rayon`.

## 3. Hardware Measurement Reporting
Training and evaluation summaries record host architecture, PyTorch device (`mps` or `cpu`), optimizer step count, wall-clock training seconds, and inference throughput (`lines_per_second`) alongside model weights.
