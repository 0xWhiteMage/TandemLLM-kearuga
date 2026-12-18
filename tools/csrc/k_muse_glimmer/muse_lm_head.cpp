#include <torch/extension.h>

void w4a16_bf16(torch::Tensor x, torch::Tensor w, torch::Tensor s, double s2, torch::Tensor y);
void w4a16_f32(torch::Tensor x, torch::Tensor w, torch::Tensor s, double s2, torch::Tensor y,
               double mult, double softcap);
