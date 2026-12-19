#include <torch/extension.h>

void muse_exl3_recon_fp8(torch::Tensor t, torch::Tensor wi8, int64_t kb, int64_t n0);
void muse_exl3_rot_in_fp8(torch::Tensor x, torch::Tensor suh, torch::Tensor xh8, torch::Tensor row_scale);
void muse_exl3_swiglu_rot_in_fp8(torch::Tensor gu, torch::Tensor suh, torch::Tensor xh8, torch::Tensor row_scale);
void muse_exl3_rot_out_bf16(torch::Tensor yp, torch::Tensor row_scale, torch::Tensor svh, torch::Tensor y);
void muse_exl3_mlp_bridge_fp8(
    torch::Tensor yp_g, torch::Tensor yp_u,
    torch::Tensor rsc_g, torch::Tensor rsc_u,
    torch::Tensor svg, torch::Tensor svu, torch::Tensor suh_d,
    torch::Tensor xh8_d, torch::Tensor rsc_d);
