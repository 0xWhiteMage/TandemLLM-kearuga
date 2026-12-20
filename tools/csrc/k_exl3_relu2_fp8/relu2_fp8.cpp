#include <torch/extension.h>

void exl3_recon_fp8_col(torch::Tensor t, torch::Tensor wi8, int64_t kb, int64_t n0);
void exl3_rot_in_fp8(torch::Tensor x, torch::Tensor suh, torch::Tensor xh8, torch::Tensor row_scale);
void exl3_rot_out_bf16(torch::Tensor yp, torch::Tensor row_scale, torch::Tensor svh, torch::Tensor y, int64_t out_unpadded);
void exl3_relu2_bridge_fp8(
    torch::Tensor yp_up, torch::Tensor rsc_up,
    torch::Tensor svh_up, torch::Tensor suh_dn,
    torch::Tensor xh8_dn, torch::Tensor rsc_dn,
    int64_t logical_i);

void moe_fp8_group_plan(
    torch::Tensor ids_flat, int64_t E, int64_t bm_chunk,
    torch::Tensor cnt, torch::Tensor off, torch::Tensor cta_end,
    torch::Tensor pair_of_sorted, torch::Tensor eid_of_sorted,
    c10::optional<torch::Tensor> sorted_of_pair,
    c10::optional<torch::Tensor> yd_inv);

void rot_in_fp8_grouped(
    torch::Tensor x,
    torch::Tensor pair_of_sorted, torch::Tensor eid_of_sorted, torch::Tensor off,
    torch::Tensor up_suh,
    torch::Tensor xh8, torch::Tensor rsc,
    int64_t S);

void moe_exl3_up_fp8_grouped(
    torch::Tensor xh8, torch::Tensor up_tr,
    torch::Tensor cnt, torch::Tensor off, torch::Tensor cta_end,
    torch::Tensor yp_up,
    int64_t kb, int64_t m_per_cta);

void moe_relu2_bridge_fp8(
    torch::Tensor yp_up, torch::Tensor rsc_up,
    torch::Tensor eid_of_sorted, torch::Tensor off,
    torch::Tensor up_svh, torch::Tensor dn_suh,
    torch::Tensor xh8_dn, torch::Tensor rsc_dn,
    int64_t logical_i);

void moe_exl3_dn_fp8_grouped(
    torch::Tensor xh8, torch::Tensor dn_tr,
    torch::Tensor rsc_dn, torch::Tensor dn_svh,
    torch::Tensor cnt, torch::Tensor off, torch::Tensor cta_end,
    c10::optional<torch::Tensor> pair_of_sorted,
    torch::Tensor yd_pair,
    int64_t kb, int64_t m_per_cta);

void moe_combine_bf16_to_bf16(
    torch::Tensor yd_pair, torch::Tensor ids, torch::Tensor wts,
    torch::Tensor out, int64_t E,
    c10::optional<torch::Tensor> sorted_of_pair);
