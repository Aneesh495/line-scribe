# Glyph Alignment and Mathematical Ambiguity for Cursive Connectors and Ligatures

## 1. Frame-to-Pixel Geometry Under Monotonic CTC
Line Scribe resizes every segmented line crop to a fixed height (`H = 48 px`, aspect-preserving width `W`) and applies a 4x horizontal downsampling factor, yielding `T = ceil(W / 4)` feature frames. Each frame `t in [0, T - 1]` spans pixel interval `[x_start(t), x_end(t)] = [t * W_orig / T, (t + 1) * W_orig / T]` in dewarped line coordinates.

Under Connectionist Temporal Classification (CTC), an alignment path `pi = (pi_1, ..., pi_T)` maps onto target string `y` by collapsing consecutive duplicate symbols and removing blank tokens `epsilon`. Because `epsilon` absorbs inter-stroke transitions and cursive ligature bridges, a character `c_k` emitted across frame interval `[t_start, t_end]` yields a spatial span `[x_start(t_start), x_end(t_end)]` rather than a hard vertical cut.

## 2. Mathematical Ambiguity in Cursive Ligatures
In connected English cursive, adjacent glyphs share horizontal entry and exit splines. Let `phi(I)` denote the column feature trajectory across an `N`-stroke valley:
- `m` vs `rn`: Both produce three downward vertical stroke extrema separated by two upper-arch connectors. When the inter-stroke gap between `r` and `n` approaches the intra-glyph arch width of `m`, the posterior mass splits across `P(pi = "m" | x)` and `P(pi = "r" epsilon "n" | x)`.
- `d` vs `cl`: A poorly closed `d` bowl followed by a tall ascender exhibits almost identical horizontal stroke density to `c` + ligature + `l`.
- `w` vs `vv`, `u` vs `ii`, and `fi`/`fl` ligatures exhibit analogous path degeneracy under CTC marginalization.

Because CTC sums over all valid monotonic alignments `B^-1(y)`, the marginal posterior over a character span can drop even when the total sequence probability is high. Line Scribe therefore computes:
1. Per-frame Shannon entropy `H(p_t) = -sum_v p_t(v) log p_t(v)`
2. Top-2 margin ambiguity checks against `AMBIGUOUS_CHAR_PAIRS`
3. Adjacent-character ligature flags (`ligature_hint`) surfaced in both `LineLattice` (`crates/ls-decode/src/lattice.rs`) and the React `LatticeInspector` panel.

## 3. Baseline Shear and Slant Sensitivity
Under slant angle `theta`, the horizontal coordinate of an ascender (`y_asc`) shifts relative to the baseline (`y_base`) by `dx = (y_base - y_asc) * tan(theta)`. Because `ConvBiGruCtc` uses 2D convolutions of receptive height 48 px before flattening, vertical features spanning ascender-to-baseline remain coupled in each frame `t`, while `VitSeqCtc` preserves cross-frame horizontal context through multi-head self-attention across the full line sequence.
