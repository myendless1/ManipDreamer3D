import torch
import torch.nn as nn
import timm

# ------------------------------
# 模型定义
# ------------------------------

class DinoIDM(nn.Module):
    def __init__(self, output_dim=7):
        super().__init__()
        self.encoder = timm.create_model('vit_small_patch14_dinov2', pretrained=True)
        # get model specific transforms (normalization, resize)
        data_config = timm.data.resolve_model_data_config(self.encoder)
        self.transforms = timm.data.create_transform(**data_config, is_training=False)

        self.encoder.head = nn.Identity()
        self.embed_dim = self.encoder.num_features

        self.embeds = nn.Embedding(20, 128)
        self.image_fc = nn.Linear(self.embed_dim * 2, 512)
        self.fc = nn.Sequential(
            nn.Linear(512 + 128, 1024),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.LeakyReLU(),
            nn.Linear(512, 256),
            nn.LeakyReLU(),
            nn.Linear(256, output_dim)
        )

    def forward(self, rgb, instr):
        img1 = rgb[:, 0]
        img2 = rgb[:, 1]
        feat1 = self.encoder(self.transforms(img1))
        feat2 = self.encoder(self.transforms(img2))
        x = torch.cat([feat1, feat2], dim=1)
        x = self.image_fc(x)
        instr_embed = self.embeds(instr)
        x = torch.cat([x, instr_embed], dim=1)
        out = self.fc(x)
        return out
    
class BaseIDM(nn.Module):

    def extract_feats(self, rgb, instr=None):
        B = rgb.size(0)
        img1 = rgb[:, 0]  # B C H W
        img2 = rgb[:, 1]  # B C H W

        # 图像特征提取（批处理）
        feat1 = self.encoder(self.transforms(img1))  # B, D
        feat2 = self.encoder(self.transforms(img2))  # B, D
        img_feats = torch.cat([feat1, feat2], dim=1)  # B, 2D

        # 光流特征处理（逐样本处理）
        flow_feats = []
        for i in range(B):
            rgb_i = rgb[i:i+1]  # shape: (1, 2, C, H, W)
            rgb_i_repeat = rgb_i.repeat(1, 5, 1, 1, 1) * 255

            pred_tracks, pred_visibility = self.flow_tracker(rgb_i_repeat, grid_size=20)  # (1, 2, 400, 2)

            # 取最后一帧的所有轨迹点坐标作为特征
            tracks = pred_tracks[0, -1]  # shape: (400, 2)
            flow_feat = tracks.reshape(-1)  # shape: (400*2,)
            flow_feats.append(flow_feat)

        # 拼接 batch 的 flow 特征
        flow_feats = torch.stack(flow_feats, dim=0)  # shape: (B, 800)

        return img_feats, flow_feats  # (B, 512), (B, 128)
    

class DinoStateIDM(nn.Module):
    def __init__(self, output_dim=7):
        super().__init__()
        self.encoder = timm.create_model('vit_small_patch14_dinov2', pretrained=True)
        # get model specific transforms (normalization, resize)
        data_config = timm.data.resolve_model_data_config(self.encoder)
        self.transforms = timm.data.create_transform(**data_config, is_training=False)

        self.encoder.head = nn.Identity()
        self.embed_dim = self.encoder.num_features

        self.embeds = nn.Embedding(20, 128)
        self.image_fc = nn.Linear(self.embed_dim * 2, 512)
        self.fc = nn.Sequential(
            nn.Linear(512, 1024),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.LeakyReLU(),
            nn.Linear(512, 256),
            nn.LeakyReLU(),
            nn.Linear(256, output_dim)
        )

    def forward(self, rgb, instr):
        img1 = rgb[:, 0]
        img2 = rgb[:, 0]
        feat1 = self.encoder(self.transforms(img1))
        feat2 = self.encoder(self.transforms(img2))
        x = torch.cat([feat1, feat2], dim=1)
        x = self.image_fc(x)
        # instr_embed = self.embeds(instr)
        # x = torch.cat([x, instr_embed], dim=1)
        out = self.fc(x)
        return out
    

class DinoMaskStateIDM(nn.Module):
    """
    To be done. Similiar to DinoStateIDM but with mask input, as AnyPos model.
    """
    def __init__(self, output_dim=7):
        super().__init__()
        self.encoder = timm.create_model('vit_small_patch14_dinov2', pretrained=True)
        # get model specific transforms (normalization, resize)
        data_config = timm.data.resolve_model_data_config(self.encoder)
        self.transforms = timm.data.create_transform(**data_config, is_training=False)

        self.encoder.head = nn.Identity()
        self.embed_dim = self.encoder.num_features

        # self.embeds = nn.Embedding(20, 128)
        self.image_fc = nn.Linear(self.embed_dim * 2, 512)
        self.fc = nn.Sequential(
            nn.Linear(512, 1024),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.LeakyReLU(),
            nn.Linear(512, 256),
            nn.LeakyReLU(),
            nn.Linear(256, output_dim)
        )

    def forward(self, rgb, instr):
        img1 = rgb[:, 0]
        img2 = rgb[:, 0]
        feat1 = self.encoder(self.transforms(img1))
        feat2 = self.encoder(self.transforms(img2))
        x = torch.cat([feat1, feat2], dim=1)
        x = self.image_fc(x)
        # instr_embed = self.embeds(instr)
        # x = torch.cat([x, instr_embed], dim=1)
        out = self.fc(x)
        return out
    
    
import torch
import torch.nn as nn
import timm

class Dino3DFlowIDM(BaseIDM):
    def __init__(self, output_dim=7):
        super().__init__()
        self.flow_tracker = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline")
        self.encoder = timm.create_model('vit_small_patch14_dinov2', pretrained=True)

        data_config = timm.data.resolve_model_data_config(self.encoder)
        self.transforms = timm.data.create_transform(**data_config, is_training=False)

        self.encoder.head = nn.Identity()
        self.embed_dim = self.encoder.num_features

        # 图像特征处理
        self.image_fc = nn.Linear(self.embed_dim * 2, 512)

        # 光流特征处理层
        self.flow_fc = nn.Sequential(
            nn.Linear(400 * 2, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )

        # 总体融合层
        self.fc = nn.Sequential(
            nn.Linear(512 + 128, 1024),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.LeakyReLU(),
            nn.Linear(512, 256),
            nn.LeakyReLU(),
            nn.Linear(256, output_dim)
        )
    
    def forward(self, rgb, instr=None):
        """
        用于训练时直接输入预提取的特征：
        - img_feat: (B, 2D)
        - flow_feat: (B, 800)
        """
        img_feats, flow_feats = self.extract_feats(rgb)  # (B, 512), (B, 128)
        img_feats = self.image_fc(img_feats)  # B, 512
        flow_feats = self.flow_fc(flow_feats)  # B, 128
        x = torch.cat([img_feats, flow_feats], dim=1)  # B, 640
        out = self.fc(x)
        return out

class Dino3DFlowDiTIDM(nn.Module):
    def __init__(self, base_model, output_dim=7, num_timesteps=1000):
        super().__init__()
        self.dit = base_model  # 上面我们构建的 DiT Transformer
        self.output_dim = output_dim
        self.num_timesteps = num_timesteps

        # Diffusion Schedule (linear beta)
        betas = torch.linspace(1e-4, 0.02, num_timesteps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1 - alphas_cumprod))

        # 时间编码（可选）
        self.time_embed = nn.Sequential(
            nn.Linear(1, 128),
            nn.ReLU(),
            nn.Linear(128, self.dit.action_tokens.size(-1))  # 与 token dim 对齐
        )

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
        return sqrt_alpha * x_start + sqrt_one_minus_alpha * noise

    def forward(self, rgb, action_gt=None, mode='train'):
        """
        mode: 'train' or 'infer'
        """
        B = rgb.size(0)

        if mode == 'train':
            assert action_gt is not None, "Training requires ground truth actions"

            # Sample random timestep t
            t = torch.randint(0, self.num_timesteps, (B,), device=rgb.device).long()
            noise = torch.randn_like(action_gt)

            # Get noisy input
            x_t = self.q_sample(action_gt, t, noise=noise)  # x_t = sqrt(a_t) x_0 + sqrt(1-a_t) * ε

            # Get condition tokens from image + flow
            cond_tokens = self.dit.get_condition_tokens(rgb)  # shape: [B, L, D]

            # Time embedding
            time_emb = self.time_embed(t.float().unsqueeze(1))  # [B, D]
            time_emb = time_emb.unsqueeze(1).expand(-1, self.dit.num_action_tokens, -1)

            # Add noisy action tokens
            action_tokens = x_t.unsqueeze(1).expand(-1, self.dit.num_action_tokens, -1) + time_emb

            # Combine
            tokens = torch.cat([cond_tokens, action_tokens], dim=1)

            tokens = tokens + self.dit.pos_embedding[:, :tokens.size(1), :]
            x = self.dit.transformer(tokens)
            action_out_tokens = x[:, -self.dit.num_action_tokens:, :]
            pred_noise = self.dit.action_head(action_out_tokens.mean(dim=1))

            return pred_noise, noise  # loss = MSE(pred_noise, true_noise)

        elif mode == 'infer':
            # Start from pure noise
            x_t = torch.randn((B, self.output_dim), device=rgb.device)

            for t_ in reversed(range(self.num_timesteps)):
                t = torch.full((B,), t_, device=rgb.device, dtype=torch.long)

                # Get condition
                cond_tokens = self.dit.get_condition_tokens(rgb)

                # Time embedding
                time_emb = self.time_embed(t.float().unsqueeze(1))
                time_emb = time_emb.unsqueeze(1).expand(-1, self.dit.num_action_tokens, -1)

                action_tokens = x_t.unsqueeze(1).expand(-1, self.dit.num_action_tokens, -1) + time_emb
                tokens = torch.cat([cond_tokens, action_tokens], dim=1)
                tokens = tokens + self.dit.pos_embedding[:, :tokens.size(1), :]
                x = self.dit.transformer(tokens)
                pred_noise = self.dit.action_head(x[:, -self.dit.num_action_tokens:, :].mean(dim=1))

                beta_t = self.betas[t].view(-1, 1)
                sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
                sqrt_recip_alpha = 1. / self.sqrt_alphas_cumprod[t].view(-1, 1)

                # Predict x_0
                x_0_pred = (x_t - sqrt_one_minus_alpha * pred_noise) / sqrt_recip_alpha

                if t_ > 0:
                    noise = torch.randn_like(x_t)
                    x_t = (
                        torch.sqrt(self.alphas_cumprod[t - 1]).view(-1, 1) * x_0_pred +
                        torch.sqrt(1 - self.alphas_cumprod[t - 1]).view(-1, 1) * noise
                    )
                else:
                    x_t = x_0_pred

            return x_t  # final denoised action

class Dino3DFlowTransformerIDM(BaseIDM):
    def __init__(self, output_dim=7,
        d_model: int = 512,             # token 隐空间维度（与之前一致）
        nheads: int = 4,
        nlayers: int = 2,
        ):
        super().__init__()
        self.flow_tracker = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline")
        self.encoder = timm.create_model('vit_small_patch14_dinov2', pretrained=True)

        data_config = timm.data.resolve_model_data_config(self.encoder)
        self.transforms = timm.data.create_transform(**data_config, is_training=False)

        self.encoder.head = nn.Identity()
        self.embed_dim = self.encoder.num_features
        self.img_feat_dim = self.encoder.num_features
        self.d_model = d_model
        
        # 将单帧视觉特征投到 d_model（注意：每帧一个 token，不做 concat；与之前 Transformer 设计一致）
        self.img_proj = nn.Sequential(
            nn.LayerNorm(self.img_feat_dim),
            nn.Linear(self.img_feat_dim, 2 * d_model),  # 中间层更宽
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
        )

        # --------- CoTracker 光流特征编码 ---------
        # 参考 Dino3DFlowIDM：先 800 -> 128，再投影到 d_model，作为一个 flow token
        
        self.flow_fc = nn.Sequential(
            nn.Linear(400 * 2, 512),   # 输入 800 → 扩展到 512
            nn.ReLU(),
            nn.Linear(512, 256),       # 第二层：512 → 256
            nn.ReLU(),
            nn.Linear(256, 128)        # 第三层：256 → 128（最终输出维度）
        )
        self.flow_proj = nn.Linear(128, d_model)
        # --------- 动作 token + 位置编码（初始化与之前一致）---------
        # token 排列: [img_t0, img_t1, flow_token, action_token] => 4 个 token
        self.action_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.action_token, std=0.02)     # 与之前相同的初始化

        self.pos_embed = nn.Parameter(torch.zeros(1, 4, d_model))
        nn.init.normal_(self.pos_embed, std=0.02)        # 与之前相同的初始化

        # --------- Transformer Encoder（主体不变）---------
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nheads,
            dim_feedforward=2 * d_model,
            batch_first=True,
            activation="gelu",
            norm_first=True
        )
        self.encoder_tr = nn.TransformerEncoder(enc_layer, num_layers=nlayers)

        # --------- 动作头（回归到 output_dim）---------
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, 256),
            nn.GELU(),
            nn.Linear(256, output_dim),
        )

    # def train_forward(self, img_feat, flow_feat, instr=None):
    def forward(self, rgbs, instr=None):
        """
        用于训练时直接输入预提取的特征：
        - img_feat: (B, 2D)
        - flow_feat: (B, 800)
        """
        img_feats, flow_feats = self.extract_feats(rgbs)  # (B, 2D), (B, 800)
        B = img_feats.shape[0]
        # 2) 投影为 Transformer tokens
        img_t0 = self.img_proj(img_feats[:,:(img_feats.shape[1]//2)])  # (B, d_model)
        img_t1 = self.img_proj(img_feats[:,(img_feats.shape[1]//2):])  # (B, d_model)
        flow_128 = self.flow_fc(flow_feats)  # (B, 128)
        flow_tok = self.flow_proj(flow_128)     # (B, d_model)

        # 3) 拼 token + 动作占位 token（新增 flow token）
        act_tok = self.action_token.expand(B, 1, self.d_model)   # (B, 1, d_model)
        tokens = torch.stack([img_t0, img_t1, flow_tok], dim=1)  # (B, 3, d_model)
        tokens = torch.cat([tokens, act_tok], dim=1)             # (B, 4, d_model)

        # 4) 加位置编码并过 Transformer
        tokens = tokens + self.pos_embed                         # (B, 4, d_model)
        enc = self.encoder_tr(tokens)                            # (B, 4, d_model)

        # 5) 取最后的 action token，回归到动作
        act_feat = enc[:, -1, :]                                 # (B, d_model)
        pred = self.head(act_feat)                               # (B, output_dim)
        return pred
    
    


class GLU(nn.Module):
    """Gated Linear Unit (feature-wise)"""
    def __init__(self, dim, hidden, p=0.1):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden * 2)
        self.fc2 = nn.Linear(hidden, dim)
        self.dropout = nn.Dropout(p)
        self.act = nn.GELU()

    def forward(self, x):
        h, g = self.fc1(x).chunk(2, dim=-1)
        h = self.act(h) * torch.sigmoid(g)
        h = self.dropout(h)
        return self.fc2(h)

class ResidualBlock(nn.Module):
    def __init__(self, dim, hidden, p=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.glu = GLU(dim, hidden, p)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        z = self.glu(self.norm(x))
        return x + self.drop(z)

class CrossGating(nn.Module):
    """
    交叉门控：用 flow 对 image 加门，用 image 对 flow 加门，再做融合。
    """
    def __init__(self, dim):
        super().__init__()
        self.gate_i = nn.Linear(dim, dim)  # gate for image from flow
        self.gate_f = nn.Linear(dim, dim)  # gate for flow  from image
        self.mix   = nn.Linear(dim * 2, dim)

    def forward(self, img, flow):
        gi = torch.sigmoid(self.gate_i(flow))
        gf = torch.sigmoid(self.gate_f(img))
        img_g = img * gi
        flow_g = flow * gf
        fused = torch.cat([img_g, flow_g], dim=-1)
        return self.mix(fused)

class DinoFlowGLU(BaseIDM):
    def __init__(
        self,
        output_dim=7,
        action_limit=None,     # e.g., tensor([lim1,...,lim7]) 或 float 标量；None 则不做限幅
        mlp_dim=512,
        hidden_dim=768,
        num_blocks=3,
        dropout=0.1,
    ):
        super().__init__()

        # ========= Backbone 占位（保持不直接用 RGB 的约束 =========
        # 仅保留以便你需要做在线推理/可视化时用；训练 forward 不会走它们。
        self.flow_tracker = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline")
        self.encoder = timm.create_model('vit_small_patch14_dinov2', pretrained=True)
        data_config = timm.data.resolve_model_data_config(self.encoder)
        self.transforms = timm.data.create_transform(**data_config, is_training=False)
        self.encoder.head = nn.Identity()
        self.embed_dim = self.encoder.num_features  # 通常 384

        # ========= 仅特征路径 =========
        # 输入 img_feat: (B, 2*D) ；flow_feat: (B, 800)
        self.img_proj  = nn.Sequential(
            nn.LayerNorm(2 * self.embed_dim),
            nn.Linear(2 * self.embed_dim, mlp_dim),
            nn.GELU(),
        )
        self.flow_proj = nn.Sequential(
            nn.LayerNorm(800),
            nn.Linear(800, mlp_dim),
            nn.GELU(),
        )

        self.fusion_gate = CrossGating(mlp_dim)

        blocks = []
        for _ in range(num_blocks):
            blocks.append(ResidualBlock(mlp_dim, hidden_dim, dropout))
        self.backbone = nn.Sequential(*blocks)

        self.head = nn.Sequential(
            nn.LayerNorm(mlp_dim),
            nn.Linear(mlp_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, output_dim),
        )

        # 可选动作限幅（例如关节速度/力矩范围）
        # self.register_buffer(
        #     "action_limit",
        #     None if action_limit is None else torch.as_tensor(action_limit, dtype=torch.float32)
        # )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @torch.no_grad()
    def encode_images(self, img_t, img_tp1):
        """
        可选：当你需要从 RGB 得到 img_feat 时调用。
        返回 (B, 2*D)。训练/评估主路径仍使用外部预提特征。
        """
        self.encoder.eval()
        x1 = self.encoder(self.transforms(img_t))
        x2 = self.encoder(self.transforms(img_tp1))
        return torch.cat([x1, x2], dim=-1)

    def forward(self, rgbs, instr=None):
        """
        训练/推理主入口（只吃特征）
        - img_feat: (B, 2D)  由 DINOv2 提取并拼接
        - flow_feat: (B, 800) 由 Co-Tracker 提取/汇聚
        - instr: 可选的条件（例如任务描述），此处留口（未使用）
        """
        img_feats, flow_feats = self.extract_feats(rgbs)  # (B, 2D), (B, 800)
        assert img_feats.dim() == 2 and flow_feats.dim() == 2, "Expect (B, F)"
        B = img_feats.shape[0]

        # 投影到同一语义空间
        i = self.img_proj(img_feats)    # (B, mlp_dim)
        f = self.flow_proj(flow_feats)  # (B, mlp_dim)

        # 交叉门控融合
        z = self.fusion_gate(i, f)     # (B, mlp_dim)

        # 多层残差 MLP
        z = self.backbone(z)           # (B, mlp_dim)

        # 动作回归头
        pred = self.head(z)            # (B, output_dim)

        # 可选：按物理范围做限幅（tanh 缩放）
        # if self.action_limit is not None:
        #     # 支持标量或逐维上限
        #     limit = self.action_limit
        #     if limit.ndim == 0:  # 标量
        #         pred = torch.tanh(pred) * limit
        #     else:                # 逐维
        #         pred = torch.tanh(pred) * limit.unsqueeze(0)

        return pred