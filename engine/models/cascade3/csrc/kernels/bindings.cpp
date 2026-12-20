#include <torch/extension.h>

void cascade3_rmsnorm_cuda(
    torch::Tensor h,
    torch::Tensor w,
    torch::Tensor out_norm,
    double eps
);

void cascade3_add_rms_cuda(
    torch::Tensor h,
    torch::Tensor d,
    torch::Tensor w,
    torch::Tensor out_h,
    torch::Tensor out_norm,
    double eps
);

void cascade3_add2_rms_cuda(
    torch::Tensor h,
    torch::Tensor d_routed,
    torch::Tensor d_shared,
    torch::Tensor w,
    torch::Tensor out_h,
    torch::Tensor out_norm,
    double eps
);

void cascade3_router_gemv_cuda(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor out,
    bool apply_sigmoid
);

void cascade3_router_topk_renorm_cuda(
    torch::Tensor scores_or_logits,
    torch::Tensor bias,
    torch::Tensor out_ids,
    torch::Tensor out_wts,
    int64_t k,
    double scale,
    double eps,
    bool apply_sigmoid
);
