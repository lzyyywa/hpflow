import torch
import torch.nn as nn
from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from models.vlm_models.text_learner import get_text_learner
import torch.nn.functional as F
from einops import rearrange
import math
import os

# [新增] 导入双曲流形计算核心
from utils.hyperbolic_utils import LorentzManifold

_tokenizer = _Tokenizer()

# ==========================================
# 🔥 [双曲柔性对齐 测地线 Loss] (替换原欧氏MSE)
# ==========================================
def flexible_hyperbolic_loss(pred_seq_hyper, true_seq_hyper, manifold, temp=0.1):
    # 1. 扩维准备计算距离矩阵
    pred_exp = pred_seq_hyper.unsqueeze(2) # [B, 8, 1, D+1]
    true_exp = true_seq_hyper.unsqueeze(1) # [B, 1, 8, D+1]
    
    # 2. 计算洛伦兹内积与黎曼距离平方 [B, 8, 8]
    prod = pred_exp * true_exp
    prod[..., 0] = -prod[..., 0]
    inner_prod = torch.sum(prod, dim=-1)
    theta = torch.clamp(-inner_prod, min=1.0 + manifold.eps)
    dist_matrix = torch.acosh(theta) ** 2 
    
    # 3. Softmax 软对齐权重
    align_weights = F.softmax(-dist_matrix / temp, dim=-1) # [B, 8, 8]
    
    # 4. 降维打击：将双曲预测和目标统一拉回原点切空间 (欧氏空间)
    pred_euclid = manifold.log_map_O_to_euclidean(pred_seq_hyper) # [B, 8, D]
    true_euclid = manifold.log_map_O_to_euclidean(true_seq_hyper) # [B, 8, D]
    
    # 5. 在标准的欧氏切空间中执行加权 MSE
    aligned_true_euclid = torch.bmm(align_weights, true_euclid)
    return F.mse_loss(pred_euclid, aligned_true_euclid.detach())

# ==========================================
# 时序流匹配专用网络
# ==========================================
class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, t):
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=t.device, dtype=torch.float32) * -embeddings)
        embeddings = t * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        if self.dim % 2 == 1:
            embeddings = F.pad(embeddings, (0, 1))
        return embeddings

class TemporalFlowNet(nn.Module):
    """联合序列流网络：专用于处理动词的 8 帧高维流形轨迹"""
    def __init__(self, feature_dim, num_frames=8, num_layers=2, nhead=8):
        super(TemporalFlowNet, self).__init__()
        self.feature_dim = feature_dim
        self.num_frames = num_frames
        self.time_mlp = nn.Sequential(
            TimeEmbedding(feature_dim),
            nn.Linear(feature_dim, feature_dim * 2),
            nn.SiLU(),
            nn.Linear(feature_dim * 2, feature_dim)
        )
        self.pos_embed = nn.Parameter(torch.randn(1, num_frames, feature_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim, nhead=nhead, dim_feedforward=feature_dim * 2,
            batch_first=True, activation="gelu", norm_first=True
        )
        self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.velocity_head = nn.Sequential(
            nn.LayerNorm(feature_dim), nn.Linear(feature_dim, feature_dim)
        )
    def forward(self, x_seq, t):
        B, T, D = x_seq.shape
        t_emb = self.time_mlp(t).unsqueeze(1).expand(-1, T, -1)
        x_input = x_seq + t_emb + self.pos_embed[:, :T, :]
        hidden_states = self.temporal_transformer(x_input)
        velocities = self.velocity_head(hidden_states)
        return velocities

class TemporalAttention(nn.Module):
    def __init__(self, feature_dim):
        super(TemporalAttention, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2), nn.LayerNorm(feature_dim // 2),
            nn.GELU(), nn.Linear(feature_dim // 2, 1)
        )
    def forward(self, x):
        return self.net(x)

# ==========================================
# 原有模块保留
# ==========================================
class FlowMLP(nn.Module):
    """原始单点流网络：专用于静态的物品(Object)和组合终点"""
    def __init__(self, feature_dim):
        super(FlowMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim + 1, feature_dim * 2), nn.LayerNorm(feature_dim * 2),
            nn.GELU(), nn.Linear(feature_dim * 2, feature_dim)
        )
    def forward(self, x, t):
        x_t = torch.cat([x, t], dim=-1)
        return self.net(x_t)

class FlowComposer(nn.Module):
    def __init__(self, feature_dim):
        super(FlowComposer, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim), nn.LayerNorm(feature_dim),
            nn.GELU(), nn.Linear(feature_dim, 2)
        )
    def forward(self, delta_v, delta_o):
        x = torch.cat([delta_v, delta_o], dim=-1)
        coeffs = self.net(x)
        return coeffs[:, 0:1], coeffs[:, 1:2]

class MLP(nn.Module):
    def __init__(self, inp_dim, out_dim, num_layers=1, relu=True, bias=True, dropout=False, norm=False, layers=[]):
        super(MLP, self).__init__()
        mod = []
        incoming = inp_dim
        for layer_ind in range(num_layers - 1):
            if len(layers) == 0: outgoing = incoming
            else: outgoing = layers[layer_ind]
            mod.append(nn.Linear(incoming, outgoing, bias=bias))
            incoming = outgoing
            if norm: mod.append(nn.LayerNorm(outgoing))
            mod.append(nn.ReLU(inplace=True))
            if dropout: mod.append(nn.Dropout(p=0.5))
        mod.append(nn.Linear(incoming, out_dim, bias=bias))
        if relu: mod.append(nn.ReLU(inplace=True))
        self.mod = nn.Sequential(*mod)
    def forward(self, x):
        return self.mod(x)

class MLP_ST(nn.Module):
    def __init__(self, inp_dim, out_dim, num_layers=1, relu=True, bias=True, dropout=False, norm=False, layers=[]):
        super(MLP_ST, self).__init__()
        mod = []
        incoming = inp_dim
        for layer_ind in range(num_layers - 1):
            if len(layers) == 0: outgoing = incoming
            else: outgoing = layers[layer_ind]
            mod.append(nn.Conv1d(incoming, outgoing, kernel_size=3, bias=bias, padding=1))
            incoming = outgoing
            if norm: mod.append(nn.LayerNorm(outgoing))
            mod.append(nn.ReLU(inplace=True))
            if dropout: mod.append(nn.Dropout(p=0.5))
        mod.append(nn.Conv1d(incoming, out_dim, kernel_size=3, bias=bias, padding=1))
        if relu: mod.append(nn.ReLU(inplace=True))
        self.mod = nn.Sequential(*mod)
    def forward(self, x):
        for o in self.mod:
            if isinstance(o, nn.LayerNorm):
                x = x.transpose(1, 2)
                x = o(x)
                x = x.transpose(1, 2)
            else: x = o(x)
        return x

class TextEncoder(nn.Module):
    def __init__(self, cfg, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        for block in self.transformer.resblocks:
            block.attn_mask = block.attn_mask[:cfg.ctx_length, :cfg.ctx_length]
        self.dtype = clip_model.dtype
    def forward(self, x, tokenized_prompts):
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x

class VideoEncoder(nn.Module):
    def __init__(self, cfg, clip_model):
        super().__init__()
        from models.vlm_models.AIM import get_aim
        self.visual = get_aim(cfg)
        self.clip_proj = clip_model.visual.proj
        self.num_frames = cfg.num_frames
    def forward(self, x):
        out = self.visual(x)
        if self.clip_proj is not None:
            out = out @ self.clip_proj
        out = rearrange(out, '(b t) d -> b d t', t=self.num_frames)
        return out

class CustomCLIP(nn.Module):
    def __init__(self, cfg, train_dataset, clip_model):
        super().__init__()
        self.verb_prompt_learner = get_text_learner(cfg, train_dataset, clip_model, 'verb')
        self.verb_tokenized_prompts = self.verb_prompt_learner.token_ids
        self.obj_prompt_learner = get_text_learner(cfg, train_dataset, clip_model, 'object')
        self.obj_tokenized_prompts = self.obj_prompt_learner.token_ids

        self.text_encoder = TextEncoder(cfg, clip_model)
        self.video_encoder = VideoEncoder(cfg, clip_model)
        self.logit_scale = clip_model.logit_scale

        try: fc_emb = cfg.fc_emb.split(',')
        except: fc_emb = [cfg.fc_emb]
        layers = [int(a) for a in fc_emb]

        self.c2c_OE1 = MLP(cfg.feat_dim, int(cfg.emb_dim), relu=cfg.relu, num_layers=cfg.nlayers, norm=True, layers=layers)
        self.c2c_OE2 = MLP(cfg.feat_dim, int(cfg.emb_dim), relu=cfg.relu, num_layers=cfg.nlayers, norm=True, layers=layers)
        self.c2c_VE1 = MLP_ST(cfg.feat_dim, int(cfg.emb_dim), relu=cfg.relu, num_layers=cfg.nlayers, norm=True, layers=layers)
        self.c2c_VE2 = MLP_ST(cfg.feat_dim, int(cfg.emb_dim), relu=cfg.relu, num_layers=cfg.nlayers, norm=True, layers=layers)

        self.c2c_text_v = nn.Linear(cfg.feat_dim, cfg.emb_dim, bias=True)
        self.c2c_text_o = nn.Linear(cfg.feat_dim, cfg.emb_dim, bias=True)
        self.c2c_f_v_e_o_com = nn.Linear(2 * cfg.emb_dim, cfg.emb_dim, bias=True)
        self.c2c_f_o_e_v_com = nn.Linear(2 * cfg.emb_dim, cfg.emb_dim, bias=True)

        self.use_flow = getattr(cfg, 'use_flow', False)
        if self.use_flow:
            # ================= [新增: 双曲引擎与超参] =================
            self.manifold = LorentzManifold(eps=1e-5)
            self.scale_text = getattr(cfg, 'scale_text', 0.5)     # 文本锚定在原点附近
            self.scale_visual = getattr(cfg, 'scale_visual', 2.0) # 视觉推向边界
            # ==========================================================

            self.flow_v_proj = nn.Linear(cfg.emb_dim, cfg.feat_dim)
            self.flow_o_proj = nn.Linear(cfg.emb_dim, cfg.feat_dim)
            self.flow_c_proj = nn.Linear(cfg.feat_dim, cfg.feat_dim)

            # 🔥 [架构精简]：动词 8 帧时序，物品 1 帧单点！
            self.v_flow = TemporalFlowNet(cfg.feat_dim, num_frames=cfg.num_frames)
            self.o_flow = FlowMLP(cfg.feat_dim)
            self.composer = FlowComposer(cfg.feat_dim)

            self.flow_temporal_attn = TemporalAttention(cfg.feat_dim)

            # 🔥 [彻底剥离组合文本扩充]：仅保留动词的 8 帧参考轨迹
            traj_path = './verb_pure_8step.pt'
            if os.path.exists(traj_path):
                print("✅ 成功加载 LLM 动词 8 帧轨迹！(组合与物品回归点到点模式)")
                self.register_buffer('verb_pure_traj', torch.load(traj_path).float())
            else:
                print(f"⚠️ 警告: 找不到 LLM 动词特征文件！请检查路径: {traj_path}")

    def forward(self, video, pairs=None, verb_labels=None, obj_labels=None):
        verb_prompts = self.verb_prompt_learner()
        raw_verb_text_features = self.text_encoder(verb_prompts, self.verb_tokenized_prompts)
        obj_prompts = self.obj_prompt_learner()
        raw_obj_text_features = self.text_encoder(obj_prompts, self.obj_tokenized_prompts)

        verb_text_features = self.c2c_text_v(raw_verb_text_features)
        obj_text_features = self.c2c_text_o(raw_obj_text_features)

        video_features = self.video_encoder(video)
        vid_feat_raw = video_features.mean(dim=-1)

        v_feat_seq_512 = video_features.permute(0, 2, 1)
        T_frames = v_feat_seq_512.shape[1]

        if self.use_flow:
            attn_logits = self.flow_temporal_attn(v_feat_seq_512)
            attn_weights = torch.softmax(attn_logits, dim=1)

        o_feat = self.c2c_OE1(vid_feat_raw)
        v_feat_t = self.c2c_VE1(video_features)

        v_feat_seq_300 = v_feat_t.permute(0, 2, 1)

        if self.use_flow:
            v_feat = torch.sum(attn_weights * v_feat_seq_300, dim=1)
        else:
            v_feat = v_feat_t.mean(dim=-1)

        o_feat_c = self.c2c_OE2(vid_feat_raw)
        v_feat_t_c = self.c2c_VE2(video_features)
        v_feat_c = v_feat_t_c.mean(dim=-1)

        if not self.use_flow:
            o_feat_normed = F.normalize(o_feat, dim=1)
            v_feat_normed = F.normalize(v_feat, dim=1)
            verb_text_features_norm = F.normalize(verb_text_features, dim=-1)
            obj_text_features_norm = F.normalize(obj_text_features, dim=-1)
            verb_logits = v_feat_normed @ verb_text_features_norm.t() * 0.5 + 0.5
            obj_logits = o_feat_normed @ obj_text_features_norm.t() * 0.5 + 0.5
            b, c = video_features.shape[0], verb_text_features.shape[-1]
            n_v, n_o = verb_logits.shape[-1], obj_logits.shape[-1]

            p_v_con_o, p_o_con_v = self.condition_module(v_feat_c, o_feat_c, verb_text_features, obj_text_features, n_o, b, c, n_v)
            p_pair_o = p_v_con_o * obj_logits.unsqueeze(1)
            p_pair_v = p_o_con_v * verb_logits.unsqueeze(-1)
            if self.training:
                return verb_logits, obj_logits, p_pair_v, p_pair_o, video_features, o_feat, v_feat, p_v_con_o, p_o_con_v
            else:
                verb_idx, obj_idx = pairs[:, 0], pairs[:, 1]
                return p_pair_o[:, verb_idx, obj_idx] + p_pair_v[:, verb_idx, obj_idx]

        else:
            B = v_feat.shape[0]
            device = video.device

            x0_v_c2c = F.normalize(v_feat, dim=-1)
            x0_o_c2c = F.normalize(o_feat, dim=-1)
            verb_text_norm_c2c = F.normalize(verb_text_features, dim=-1)
            obj_text_norm_c2c = F.normalize(obj_text_features, dim=-1)

            logits_v_base = x0_v_c2c @ verb_text_norm_c2c.t() * 0.5 + 0.5
            logits_o_base = x0_o_c2c @ obj_text_norm_c2c.t() * 0.5 + 0.5

            p_v_con_o, p_o_con_v = self.condition_module(v_feat_c, o_feat_c, verb_text_features, obj_text_features, logits_o_base.shape[-1], B, verb_text_features.shape[-1], logits_v_base.shape[-1])
            p_pair_o = p_v_con_o * logits_o_base.unsqueeze(1)
            p_pair_v = p_o_con_v * logits_v_base.unsqueeze(-1)

            if self.training:
                # ====== 1. 基础欧氏特征提取 (保持不变) ======
                v_feat_seq_d, o_feat_d, vid_feat_d = v_feat_seq_300.detach(), o_feat.detach(), vid_feat_raw.detach()
                raw_v_text_d, raw_o_text_d = raw_verb_text_features.detach(), raw_obj_text_features.detach()

                e_x0_v = F.normalize(self.flow_v_proj(v_feat_seq_d), dim=-1)
                e_x0_o = F.normalize(self.flow_o_proj(o_feat_d), dim=-1)
                e_x0_c = F.normalize(self.flow_c_proj(vid_feat_d), dim=-1)

                e_v, e_o = F.normalize(raw_v_text_d, dim=-1), F.normalize(raw_o_text_d, dim=-1)
                e_tgt_v_seq = F.normalize(self.verb_pure_traj[verb_labels].to(device), dim=-1)
                e_tgt_o_pt = e_o[obj_labels]

                # ====== 2. 【核心】双曲向心初始化 (Centripetal Alignment) ======
                x0_v_hyper = self.manifold.exp_map_O_from_euclidean(e_x0_v * self.scale_visual)
                x0_o_hyper = self.manifold.exp_map_O_from_euclidean(e_x0_o * self.scale_visual)
                x0_c_hyper = self.manifold.exp_map_O_from_euclidean(e_x0_c * self.scale_visual)

                tgt_v_hyper = self.manifold.exp_map_O_from_euclidean(e_tgt_v_seq * self.scale_text)
                tgt_o_hyper = self.manifold.exp_map_O_from_euclidean(e_tgt_o_pt * self.scale_text)

                # ====== 3. 双曲流形上的时序演化 (中间状态采样) ======
                t = torch.rand(B, 1, device=device)
                t_seq = t.unsqueeze(-1)
                
                # 为保证几何合法性，利用原点欧氏切空间插值后投射回双曲流形
                xt_v_euclid = (1 - t_seq) * (e_x0_v * self.scale_visual) + t_seq * (e_tgt_v_seq * self.scale_text)
                xt_o_euclid = (1 - t) * (e_x0_o * self.scale_visual) + t * (e_tgt_o_pt * self.scale_text)
                xt_v_hyper = self.manifold.exp_map_O_from_euclidean(xt_v_euclid)
                xt_o_hyper = self.manifold.exp_map_O_from_euclidean(xt_o_euclid)

                # ====== 4. 网络预测：接收空间特征，输出切线速度 ======
                # 丢弃第0维时间维，将空间特征喂给原有的欧氏网络
                pred_v_euclid_seq = self.v_flow(xt_v_hyper[..., 1:], t)
                pred_o_euclid_pt = self.o_flow(xt_o_hyper[..., 1:], t)

                # 补零升维 -> 正交投影到流形当前点 xt 的切空间
                v_zeros = torch.zeros((*pred_v_euclid_seq.shape[:-1], 1), device=device)
                o_zeros = torch.zeros((*pred_o_euclid_pt.shape[:-1], 1), device=device)
                v_tangent_seq = self.manifold.proj_tangent(xt_v_hyper, torch.cat([v_zeros, pred_v_euclid_seq], dim=-1))
                o_tangent_pt = self.manifold.proj_tangent(xt_o_hyper, torch.cat([o_zeros, pred_o_euclid_pt], dim=-1))

                # 指数映射：沿着切线走一小步，得到预测的下一个流形状态
                pred_next_v_hyper = self.manifold.exp_map_x(xt_v_hyper, v_tangent_seq)
                pred_next_o_hyper = self.manifold.exp_map_x(xt_o_hyper, o_tangent_pt)

                # ====== 5. t=0 时的推演与 Composer 桥接 (解决局部性难题) ======
                t_zero = torch.zeros(B, 1, device=device)
                pred_v0_euclid_seq = self.v_flow(x0_v_hyper[..., 1:], t_zero)
                pred_o0_euclid_pt = self.o_flow(x0_o_hyper[..., 1:], t_zero)

                # Attention聚合 (此时的 v0 还在局部欧氏特征内，聚合合法！)
                pred_v0_euclid_pt = torch.sum(attn_weights.detach() * pred_v0_euclid_seq, dim=1)

                # 【核心桥接】直接将欧氏速度丢给 Composer 获取融合系数
                pred_a, pred_b = self.composer(pred_v0_euclid_pt, pred_o0_euclid_pt)
                pred_c0_euclid_pt = pred_a * pred_v0_euclid_pt + pred_b * pred_o0_euclid_pt

                # 升维 -> 投影到全局特征 x0_c 的切空间 -> 推演终点
                c_zeros = torch.zeros((*pred_c0_euclid_pt.shape[:-1], 1), device=device)
                c_tangent_pt = self.manifold.proj_tangent(x0_c_hyper, torch.cat([c_zeros, pred_c0_euclid_pt], dim=-1))
                pred_x1_c_hyper = self.manifold.exp_map_x(x0_c_hyper, c_tangent_pt)

                # ====== 6. Loss 计算 (Path-Decoupled Objective) ======
                # 构造真实的 Next Step (原点切空间平移近似)
                true_next_v_euclid = xt_v_euclid + (e_tgt_v_seq * self.scale_text - e_x0_v * self.scale_visual)
                true_next_o_euclid = xt_o_euclid + (e_tgt_o_pt * self.scale_text - e_x0_o * self.scale_visual)
                true_next_v_hyper = self.manifold.exp_map_O_from_euclidean(true_next_v_euclid)
                true_next_o_hyper = self.manifold.exp_map_O_from_euclidean(true_next_o_euclid)

                # 动词 8 帧：调用刚才新写的双曲柔性对齐 MSE
                loss_mse_v = flexible_hyperbolic_loss(pred_next_v_hyper, true_next_v_hyper, self.manifold)
                
                # 物品 1 帧：直接计算两点的黎曼距离平方
                loss_mse_o = self.manifold.sq_dist(pred_next_o_hyper, true_next_o_hyper).mean()
                loss_mse_c = torch.tensor(0.0, device=device, requires_grad=True)

                # 组合终点：强行将组合推演终点锚定在双曲流形的文本区
                e_tgt_c = F.normalize(e_v[verb_labels] + e_o[obj_labels], dim=-1)
                tgt_c_hyper = self.manifold.exp_map_O_from_euclidean(e_tgt_c * self.scale_text)
                loss_endpoint_mse = self.manifold.sq_dist(pred_x1_c_hyper, tgt_c_hyper).mean()

                # ---- 构造 return dict (为了不破坏上层 train.py) ----
                logits_c = p_pair_o[:, pairs[:, 0], pairs[:, 1]] + p_pair_v[:, pairs[:, 0], pairs[:, 1]] if pairs is not None else None
                logits_v_flow = F.normalize(e_x0_v.mean(1) + pred_v0_euclid_pt, dim=-1) @ e_v.t() if pairs is not None else None
                logits_o_flow = F.normalize(e_x0_o + pred_o0_euclid_pt, dim=-1) @ e_o.t() if pairs is not None else None
                logits_c_flow = F.normalize(e_x0_c + pred_c0_euclid_pt, dim=-1) @ F.normalize(e_tgt_c, dim=-1).t() if pairs is not None else None

                return {
                    "logits_v": logits_v_base, "logits_o": logits_o_base, "logits_c": logits_c,
                    "logits_v_flow": logits_v_flow, "logits_o_flow": logits_o_flow, "logits_c_flow": logits_c_flow,
                    "loss_soft_align_v": loss_mse_v,
                    "loss_soft_align_o": loss_mse_o,
                    "loss_soft_align_c": loss_mse_c, 
                    "loss_endpoint_mse": loss_endpoint_mse,
                    "pred_v_v_seq": None, "pred_v_c_seq": None, # 不再需要可视化
                    "true_v_v_seq": None, "true_v_c_seq": None, 
                    "pred_v_o": None, "true_v_o": None,
                    "pred_a": pred_a, "pred_b": pred_b, "raw_v_v_0": pred_v0_euclid_pt, "raw_v_o_0": pred_o0_euclid_pt,
                    "true_v_c": None, "pred_x1_c_0": e_x0_c + pred_c0_euclid_pt, "target_x1_c": e_tgt_c,
                    "logit_scale": self.logit_scale
                }

            else:
                # ====== 测试阶段推理 ======
                t_zero = torch.zeros(B, 1, device=device)
                x0_v_flow_seq = F.normalize(self.flow_v_proj(v_feat_seq_300), dim=-1)
                x0_o_flow = F.normalize(self.flow_o_proj(o_feat), dim=-1)
                x0_c_flow = F.normalize(self.flow_c_proj(vid_feat_raw), dim=-1)

                raw_verb_text_norm = F.normalize(raw_verb_text_features, dim=-1)
                raw_obj_text_norm = F.normalize(raw_obj_text_features, dim=-1)

                pred_v_v_0_seq = self.v_flow(x0_v_flow_seq, t_zero)
                
                pred_v_v = torch.sum(attn_weights * pred_v_v_0_seq, dim=1)
                pred_v_o = self.o_flow(x0_o_flow, t_zero)

                pred_a, pred_b = self.composer(pred_v_v, pred_v_o)
                pred_v_c = pred_a * pred_v_v + pred_b * pred_v_o
                pred_x1_c_0 = x0_c_flow + 1.0 * pred_v_c

                verb_idx, obj_idx = pairs[:, 0], pairs[:, 1]
                c2c_graph_logits = p_pair_o[:, verb_idx, obj_idx] + p_pair_v[:, verb_idx, obj_idx]

                # 🔥 [测试期终极杀招]：没有死板的 DTW 裁判，直接用最稳健的 Endpoint 打分！
                pair_text_features_raw = raw_verb_text_norm[verb_idx] + raw_obj_text_norm[obj_idx]
                flow_explicit_logits = F.normalize(pred_x1_c_0, dim=-1) @ F.normalize(pair_text_features_raw, dim=-1).t() * 0.5 + 0.5

                # 最终组合分：你可以根据需要在外部或这里微调 1.0 的比例 (比如 0.3, 0.4 等)
                com_logits = c2c_graph_logits + 1.0 * flow_explicit_logits
                return com_logits

    def condition_module(self, v_feat_c, o_feat_c, v_emb, o_emb, n_o, b, c, n_v):
        v_emb_normed = F.normalize(v_emb, dim=1)
        o_emb_normed = F.normalize(o_emb, dim=1)
        f_v_e_o = self.c2c_f_v_e_o_com(torch.cat([v_feat_c.unsqueeze(1).repeat(1, n_o, 1), o_emb.unsqueeze(0).repeat(b, 1, 1)], dim=-1).view(-1, c * 2))
        f_v_e_o_norm = F.normalize(f_v_e_o, dim=-1).view(b, n_o, c)
        f_o_e_v = self.c2c_f_o_e_v_com(torch.cat([o_feat_c.unsqueeze(1).repeat(1, n_v, 1), v_emb.unsqueeze(0).repeat(b, 1, 1)], dim=-1).view(-1, c * 2))
        f_o_e_v_norm = F.normalize(f_o_e_v, dim=-1).view(b, n_v, c)
        p_v_con_o = torch.einsum('bnc,mc->bnm', f_v_e_o_norm, v_emb_normed) * 0.5 + 0.5
        p_v_con_o = p_v_con_o.permute(0, 2, 1)
        p_o_con_v = torch.einsum('bnc,mc->bnm', f_o_e_v_norm, o_emb_normed) * 0.5 + 0.5
        return p_v_con_o, p_o_con_v

def load_clip_to_cpu(cfg):
    backbone_name = cfg.backbone
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    model = clip.build_model(state_dict or model.state_dict())
    return model

def build_model(train_dataset,cfg):
    print(f"Loading CLIP (backbone: {cfg.backbone})")
    clip_model = load_clip_to_cpu(cfg)
    clip_model.float()
    print("Building custom CLIP")
    model = CustomCLIP(cfg, train_dataset, clip_model)
    print("Turning off gradients in both the image and the text encoder")
    for name, param in model.named_parameters():
        param.requires_grad_(False)
        if "prompt_learner" in name:
            if cfg.learn_input_method != 'zero':
                if cfg.learn_input_method in ['coop', 'csp', 'spm']:
                    if any(key in name for key in ['prompt_vectors', 'obj_embedding', 'verb_embedding', 'comp_embedding']):
                        param.requires_grad_(True)
        elif 'video_encoder' in name:
            if any(key in name for key in ['temporal_embedding', 'ln_post', 'Adapter', 'clip_proj']):
                param.requires_grad = True
        elif any(key in name for key in ['c2c', 'flow', 'composer']):
            param.requires_grad = True
    return model