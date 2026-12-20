#include <torch/extension.h>
#include <vector>

void nope_gqa_prep_multi(
    torch::Tensor qkv,
    std::vector<torch::Tensor> kcs,
    std::vector<torch::Tensor> vcs,
    std::vector<torch::Tensor> slots,
    std::vector<int64_t> m_lens,
    int64_t hq,
    int64_t hk,
    int64_t d);

void nope_gqa_rows_multi(
    torch::Tensor q,
    std::vector<torch::Tensor> kcs,
    std::vector<torch::Tensor> vcs,
    std::vector<torch::Tensor> ctls,
    std::vector<torch::Tensor> ancs,
    std::vector<int64_t> m_lens,
    torch::Tensor pm,
    torch::Tensor pl,
    torch::Tensor pacc,
    torch::Tensor out,
    int64_t ns,
    int64_t subsegs_per_cta,
    double scale);

void nope_gqa_combine(
    torch::Tensor pm,
    torch::Tensor pl,
    torch::Tensor pacc,
    torch::Tensor out,
    int64_t ns);

void nope_gqa_kv_commit_layers_multi(
    std::vector<torch::Tensor> kcs,
    std::vector<torch::Tensor> vcs,
    std::vector<torch::Tensor> srcs,
    std::vector<torch::Tensor> dsts,
    int64_t L,
    int64_t E);
