#include <torch/extension.h>

void exl3_r128_rot_in(torch::Tensor x, torch::Tensor suh, torch::Tensor xh);
void exl3_relu2_rot_in(torch::Tensor u, torch::Tensor suh, torch::Tensor xh, int64_t logical_width);
void exl3_r128_gemm(
    torch::Tensor xh, torch::Tensor t, torch::Tensor svh, torch::Tensor y,
    int64_t kb, int64_t cfg, int64_t wk, int64_t S,
    int64_t b1, int64_t b2, int64_t b3,
    int64_t v_cut, double mult, double softcap);
