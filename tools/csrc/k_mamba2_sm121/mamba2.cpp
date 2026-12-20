#include <torch/extension.h>
#include <vector>

void mamba2_conv_dyn_multi_cuda(
    torch::Tensor xbc_all,
    torch::Tensor dt_raw_all,
    torch::Tensor wc,
    torch::Tensor cb,
    torch::Tensor dt_bias,
    std::vector<torch::Tensor> conv_states,
    std::vector<torch::Tensor> srcs,
    std::vector<torch::Tensor> out_ys,
    std::vector<torch::Tensor> out_dts,
    std::vector<torch::Tensor> out_xs,
    int64_t M,
    double dt_min,
    double dt_max,
    bool save_x,
    bool write_shift
);

void mamba2_ssm_walk_multi_cuda(
    std::vector<torch::Tensor> ys,
    std::vector<torch::Tensor> dts,
    torch::Tensor A,
    torch::Tensor d_skip,
    std::vector<torch::Tensor> Ss,
    std::vector<torch::Tensor> tiles,
    std::vector<torch::Tensor> ctls,
    torch::Tensor out_all,
    int64_t M,
    int64_t G,
    bool write_final
);

void mamba2_commit_indexed_cuda(
    torch::Tensor rec_x,
    torch::Tensor rec_y,
    torch::Tensor rec_dt,
    torch::Tensor idx,
    torch::Tensor S,
    torch::Tensor conv_st,
    torch::Tensor A,
    int64_t G,
    int64_t n
);

void mamba2_commit_layers_multi_cuda(
    std::vector<torch::Tensor> rec_ys,
    std::vector<torch::Tensor> rec_dts,
    std::vector<torch::Tensor> rec_xs,
    std::vector<torch::Tensor> Ss,
    std::vector<torch::Tensor> convs,
    std::vector<torch::Tensor> As,
    std::vector<std::vector<int64_t>> paths,
    int64_t L,
    int64_t E,
    int64_t G
);

void mamba2_chunk_conv_dyn_cuda(
    torch::Tensor xbc_raw,
    torch::Tensor dt_raw,
    torch::Tensor conv_st,
    torch::Tensor wc,
    torch::Tensor cb,
    torch::Tensor dt_bias,
    torch::Tensor x_out,
    torch::Tensor B_pack,
    torch::Tensor C_pack,
    torch::Tensor dt_out,
    int64_t H,
    int64_t D,
    int64_t N,
    int64_t G,
    int64_t chunk_size,
    double dt_min,
    double dt_max
);

void mamba2_ssd_prep_cuda(
    torch::Tensor x,
    torch::Tensor dt,
    torch::Tensor A,
    torch::Tensor acum,
    torch::Tensor exp_acum,
    torch::Tensor tot_decay,
    torch::Tensor xdt,
    torch::Tensor xdt_dec_T,
    int64_t G,
    int64_t chunk_size
);

void mamba2_ssd_pack_bc_cuda(
    torch::Tensor B,
    torch::Tensor C,
    torch::Tensor B_pack,
    torch::Tensor C_pack,
    int64_t chunk_size
);

void mamba2_ssd_mask_cb_cuda(
    torch::Tensor CB,
    torch::Tensor acum,
    torch::Tensor Mx
);

void mamba2_ssd_state_scan_cuda(
    torch::Tensor S0,
    torch::Tensor chunk_states,
    torch::Tensor tot_decay,
    torch::Tensor S_in,
    torch::Tensor S_final
);

void mamba2_ssd_epilogue_f32_cuda(
    torch::Tensor y_intra,
    torch::Tensor y_inter,
    torch::Tensor exp_acum,
    torch::Tensor y_out,
    int64_t T
);

void mamba2_ssd_epilogue_skip_bf16_cuda(
    torch::Tensor y_intra,
    torch::Tensor y_inter,
    torch::Tensor exp_acum,
    torch::Tensor x,
    torch::Tensor d_skip,
    torch::Tensor y_out,
    int64_t T
);

void mamba2_chunk_conv_dyn_bf16_cuda(
    torch::Tensor xbc_raw,
    torch::Tensor dt_raw,
    torch::Tensor conv_st,
    torch::Tensor wc,
    torch::Tensor cb,
    torch::Tensor dt_bias,
    torch::Tensor x_out,
    torch::Tensor B_pack_bf16,
    torch::Tensor C_pack_bf16,
    torch::Tensor dt_out,
    int64_t H,
    int64_t D,
    int64_t N,
    int64_t G,
    int64_t chunk_size,
    double dt_min,
    double dt_max
);

void mamba2_ssd_prep_bf16_cuda(
    torch::Tensor x,
    torch::Tensor dt,
    torch::Tensor A,
    torch::Tensor acum,
    torch::Tensor exp_acum,
    torch::Tensor tot_decay,
    torch::Tensor xdt_bf16,
    torch::Tensor xdt_dec_T_bf16,
    int64_t G,
    int64_t chunk_size
);

void mamba2_ssd_pack_bc_bf16_cuda(
    torch::Tensor B,
    torch::Tensor C,
    torch::Tensor B_pack_bf16,
    torch::Tensor C_pack_bf16,
    int64_t chunk_size
);

void mamba2_ssd_mask_cb_bf16_cuda(
    torch::Tensor CB_bf16,
    torch::Tensor acum,
    torch::Tensor Mx_bf16
);

void mamba2_ssd_state_scan_bf16_cuda(
    torch::Tensor S0,
    torch::Tensor chunk_states_bf16,
    torch::Tensor tot_decay,
    torch::Tensor S_in_bf16,
    torch::Tensor S_final
);

void mamba2_ssd_epilogue_bf16_to_f32_cuda(
    torch::Tensor y_intra_bf16,
    torch::Tensor y_inter_bf16,
    torch::Tensor exp_acum,
    torch::Tensor y_out_f32,
    int64_t T
);

void mamba2_ssd_epilogue_bf16_skip_bf16_cuda(
    torch::Tensor y_intra_bf16,
    torch::Tensor y_inter_bf16,
    torch::Tensor exp_acum,
    torch::Tensor x,
    torch::Tensor d_skip,
    torch::Tensor y_out_bf16,
    int64_t T
);

void mamba2_gated_rmsnorm_cuda(
    torch::Tensor o,
    torch::Tensor z,
    torch::Tensor w,
    torch::Tensor out,
    double eps,
    int64_t group_size,
    bool sigmoid
);
