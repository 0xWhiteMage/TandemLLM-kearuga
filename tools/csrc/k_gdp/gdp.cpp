#include <torch/extension.h>
#include <vector>

torch::Tensor gdp_seq_prefill_cuda(
    torch::Tensor y,
    torch::Tensor g,
    torch::Tensor beta,
    torch::Tensor S,
    int64_t num_householder,
    int64_t bv
);

torch::Tensor gdp_wy_prefill_cuda(
    torch::Tensor y,
    torch::Tensor g,
    torch::Tensor beta,
    torch::Tensor S,
    int64_t num_householder
);

void gdp_conv_silu_multi_cuda(
    torch::Tensor x_all,
    torch::Tensor wc,
    std::vector<torch::Tensor> states,
    std::vector<torch::Tensor> srcs,
    std::vector<torch::Tensor> out_ys,
    std::vector<torch::Tensor> out_xs,
    int64_t M,
    bool save_x,
    bool shift
);

void gdp_rows_multi_cuda(
    std::vector<torch::Tensor> ys,
    torch::Tensor g_all,
    torch::Tensor beta_all,
    std::vector<torch::Tensor> Ss,
    std::vector<torch::Tensor> tiles,
    std::vector<torch::Tensor> ctls,
    std::vector<torch::Tensor> rec_gs,
    std::vector<torch::Tensor> rec_bs,
    torch::Tensor out_all,
    int64_t M,
    int64_t num_householder,
    bool save_gb,
    bool write_final
);

void gdp_commit_indexed_cuda(
    torch::Tensor rec_y,
    torch::Tensor rec_g,
    torch::Tensor rec_b,
    torch::Tensor rec_x,
    torch::Tensor idx,
    torch::Tensor S,
    torch::Tensor conv_st,
    int64_t num_householder,
    int64_t n
);

void gdp_commit_layers_multi_cuda(
    std::vector<torch::Tensor> rec_ys,
    std::vector<torch::Tensor> rec_gs,
    std::vector<torch::Tensor> rec_bs,
    std::vector<torch::Tensor> rec_xs,
    std::vector<torch::Tensor> Ss,
    std::vector<torch::Tensor> convs,
    std::vector<std::vector<int64_t>> paths,
    int64_t L,
    int64_t E,
    int64_t num_householder
);
