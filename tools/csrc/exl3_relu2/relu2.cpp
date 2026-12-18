void nh_relu2_up(torch::Tensor x, torch::Tensor ids, torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv, torch::Tensor a, int64_t kbmax, double clamp_scale);
void nh_relu2_down(torch::Tensor a, torch::Tensor ids, torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv, torch::Tensor yd, int64_t kbmax, bool out_f32);
void nh_relu2_groups(torch::Tensor ids, torch::Tensor order, torch::Tensor g, torch::Tensor ng, int64_t E, int64_t gr, c10::optional<torch::Tensor> yd);
void nh_relu2_groups_fast(torch::Tensor ids, torch::Tensor g, torch::Tensor ng, int64_t E, int64_t gr, c10::optional<torch::Tensor> yd);
void nh_relu2_up_group(torch::Tensor x, torch::Tensor g, torch::Tensor ng, int64_t S, torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv, torch::Tensor a, int64_t kbmax, double clamp_scale, int64_t gr);
void nh_relu2_down_group(torch::Tensor a, torch::Tensor g, torch::Tensor ng, torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv, torch::Tensor yd, int64_t kbmax, bool out_f32, int64_t gr);
void nh_pair_act_rot(torch::Tensor y, torch::Tensor eid, torch::Tensor prow, torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv, torch::Tensor xh, int64_t act_kind, double clamp_scale);
