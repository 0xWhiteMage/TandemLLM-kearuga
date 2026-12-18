#include <torch/extension.h>

void mxfp8_linear_sm121_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor scale_u8,
    c10::optional<torch::Tensor> bias,
    torch::Tensor out,
    bool row_scale
);

void mxfp8_dequant_bf16_cuda(
    torch::Tensor weight,
    torch::Tensor scale_u8,
    torch::Tensor out_bf16,
    bool row_scale
);
