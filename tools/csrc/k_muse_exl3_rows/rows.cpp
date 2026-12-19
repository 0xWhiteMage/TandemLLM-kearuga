#include <torch/extension.h>

void muse_exl3_rot_in(torch::Tensor x, torch::Tensor suh, torch::Tensor xh);
void muse_exl3_swiglu_rot_in(torch::Tensor gu, torch::Tensor suh, torch::Tensor xh);
void muse_exl3_gemm(
    torch::Tensor xh, torch::Tensor t, torch::Tensor svh, torch::Tensor y,
    int64_t kb, int64_t cfg, int64_t wk, int64_t S,
    int64_t b1, int64_t b2, int64_t b3,
    int64_t v_cut, double mult, double softcap);
