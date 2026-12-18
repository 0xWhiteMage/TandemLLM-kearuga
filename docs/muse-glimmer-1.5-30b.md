# Muse Glimmer 1.5 30B in TandemEngine

Native TandemEngine support for the `meta-models/Muse-Glimmer-1.5-30B` family (`muse_glimmer` architecture):

- **Backbone:** 52-layer dense transformer (`H=6656`, `I=19968`, `vocab=202048`), 3:1 hybrid attention (39 SWA-2048 layers with NeoX RoPE `theta=500000` + 13 Global NoPE layers), gated 32Q/2KV GQA (`D=128`, `qk_scale_factor=3.87`), sandwich norms (weightless FP32 `pow` embed/qk norms, centered FP32 `rsqrt` `1e-5`/`1e-8` per-layer norms, uncentered FP32 `pow` final norm), true FP32 `lm_head` with `output_multiplier=0.19611613513818404` and `final_logit_softcapping=20.0`.
- **Assistant Drafter:** Companion 5-layer DFlash-2 assistant (`block_size=16`, grouped dynamic causal convolutions `taps=2, group_size=16`, bidirectional-in-block + SWA-2048 context attention, rank-256 top-16 `CandidateSelector`).
- **Vision:** 50-layer ViT-G/14 vision tower (`H=1536`, `use_ij_pos_encoding=True`, Lanczos smart resize, channel-first 2x2 pixel shuffle, GELU adapter + weightless `pow` projection norm).
- **Tool Calling & Channels:** Native `atem_xml` parser/rewriter and recipient-channel streaming automaton (`self`, `commentary`, `user`, `<tool_name>`).

Live DGX Spark GB10 benchmark tables and quality measurements will be populated during Phase E verification.
