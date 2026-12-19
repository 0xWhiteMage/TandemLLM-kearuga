#include <torch/extension.h>

void w4a16_bf16(torch::Tensor x, torch::Tensor w, torch::Tensor s, double s2, torch::Tensor y);
void w4a16_f32(torch::Tensor x, torch::Tensor w, torch::Tensor s, double s2, torch::Tensor y,
               double mult, double softcap);
void commit_muse_all(
    torch::Tensor kr_ptrs, torch::Tensor vr_ptrs,
    torch::Tensor bk_ptrs, torch::Tensor bv_ptrs,
    torch::Tensor wpos_ptrs,
    torch::Tensor gk_ptrs, torch::Tensor gv_ptrs, torch::Tensor gsh,
    int64_t tap_ring_ptr, int64_t tap_scratch_ptr, int64_t tap_pos_ptr,
    torch::Tensor idx_arr, torch::Tensor src_arr, torch::Tensor dst_arr,
    int64_t hk, int64_t W, int64_t bk_rows, int64_t D,
    int64_t n_taps, int64_t tap_cap, int64_t tap_H, int64_t moved);
