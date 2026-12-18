#include <torch/extension.h>

void mxfp4_moe_rows_sm121_cuda(
    torch::Tensor x,
    torch::Tensor ids_flat,
    torch::Tensor w1, torch::Tensor s1,
    torch::Tensor w2, torch::Tensor s2,
    torch::Tensor ex_cnt,
    torch::Tensor ex_pairs,
    torch::Tensor active_ex,
    torch::Tensor active_n,
    torch::Tensor mid,
    torch::Tensor out,
    int64_t S_topk,
    int64_t act_kind,
    double clamp_scale
);

void mxfp4_moe_prefill_sm121_cuda(
    torch::Tensor x,
    torch::Tensor ids_flat,
    torch::Tensor w1, torch::Tensor s1,
    torch::Tensor w2, torch::Tensor s2,
    torch::Tensor ex_cnt,
    torch::Tensor ex_off,
    torch::Tensor pair_slot,
    torch::Tensor sorted_pairs,
    torch::Tensor tile_ex,
    torch::Tensor tile_start,
    torch::Tensor tile_cnt,
    torch::Tensor total_tiles,
    torch::Tensor mid,
    torch::Tensor out,
    int64_t S_topk,
    int64_t act_kind,
    double clamp_scale
);
