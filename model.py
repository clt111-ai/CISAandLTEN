# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import clip
from config import Config


# ========== 基础模块 ==========
class LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.act = QuickGELU()
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


# ========== 适配器 Transformer 块（集成终版 ASR） ==========
class AdapterBlock(nn.Module):
    def __init__(self, dim, num_heads, config, layer_idx):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.config = config
        self.layer_idx = layer_idx

        # 标准注意力投影
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.norm1 = LayerNorm(dim)
        self.mlp = MLP(dim)
        self.norm2 = LayerNorm(dim)

        # ASR 参数
        self.beta = config.asr_beta
        self.tau = config.asr_tau

        # 门控融合（ASR 的可学习部分）
        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * self.head_dim, self.head_dim),
            nn.GELU(),
            nn.Linear(self.head_dim, self.head_dim),
            nn.Sigmoid()
        )

        # CLIP 特征融合层（仅部分层启用）
        if layer_idx in [0, 2, 4, 6]:
            clip_layer_idx = config.clip_interaction_layers[[0, 2, 4, 6].index(layer_idx)]
            self.clip_fusion = nn.Sequential(
                nn.Conv2d(1024, dim, 1),
                nn.GELU()
            )
        else:
            self.clip_fusion = None

    def _attention(self, x):
        B, T, C = x.shape
        H = self.num_heads
        d = self.head_dim

        # 1. 投影
        q = self.q_proj(x).reshape(B, T, H, d).permute(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, T, H, d).permute(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, H, d).permute(0, 2, 1, 3)

        # 2. 标准注意力矩阵
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * (d ** -0.5)
        A = F.softmax(attn_scores, dim=-1)

        # 3. 主干特征：原始 Value 聚合（永不压制）
        O_base = torch.matmul(A, v)                 # (B, H, T, d)

        # ----- 终版 ASR 旁路分支 -----
        if self.config.use_asr:
            # 提取 CLS 对 patch 的注意力 (CLS 为 token 0)
            a_c = A[:, :, 0, 1:]                     # (B, H, N_patches)
            s = F.softmax(a_c, dim=-1)               # 显著度分布

            # 压制系数
            gamma_patch = torch.exp(-self.beta * s)  # (B, H, N_patches)
            gamma_cls = torch.ones(B, H, 1, device=x.device)
            Gamma = torch.cat([gamma_cls, gamma_patch], dim=-1)  # (B, H, T)

            # 训练时跨头洗牌（防抖），推理时不洗牌
            if self.training:
                perm = torch.randperm(H, device=x.device)
                Gamma = Gamma[:, perm, :]

            # 压制 Value（仅用于 ASR 分支）
            v_tilde = v * Gamma.unsqueeze(-1)        # (B, H, T, d)

            # 反注意力矩阵
            attn_inv_scores = -attn_scores * self.tau
            A_inv = F.softmax(attn_inv_scores, dim=-1)
            O_micro = torch.matmul(A_inv, v_tilde)   # (B, H, T, d)

            # 门控融合
            comb = torch.cat([O_base, O_micro], dim=-1)          # (B, H, T, 2d)
            comb_flat = comb.reshape(B * H, T, 2 * d)
            g = self.gate_mlp(comb_flat)                        # (B*H, T, d)
            g = g.reshape(B, H, T, d)

            O_final = O_base + g * O_micro                       # 残差注入
        else:
            # 禁用 ASR，直接使用标准注意力输出
            O_final = O_base

        # 输出投影
        attn_output = O_final.permute(0, 2, 1, 3).reshape(B, T, C)
        out = self.out_proj(attn_output)
        return out, A

    def forward(self, x, clip_features=None):
        residual = x
        x_norm = self.norm1(x)
        attn_out, attn_weights = self._attention(x_norm)
        x = residual + attn_out

        residual = x
        x_norm = self.norm2(x)
        mlp_out = self.mlp(x_norm)
        x = residual + mlp_out

        # ----- CLIP 特征融合（修正版） -----
        if self.clip_fusion is not None and clip_features is not None:
            clip_layer_idx = self.config.clip_interaction_layers[
                [0, 2, 4, 6].index(self.layer_idx)
            ]
            if clip_layer_idx in clip_features:
                clip_seq = clip_features[clip_layer_idx]   # 形状已统一为 (B, L, C)
                # 去掉 CLS token（假设 L = N_patches + 1，N_patches 为完全平方数）
                if clip_seq.shape[1] - 1 == (int(math.sqrt(clip_seq.shape[1] - 1)) ** 2):
                    clip_seq = clip_seq[:, 1:, :]          # (B, N_patches, C)
                B_f, N_f, C_f = clip_seq.shape
                H_w = int(math.sqrt(N_f))
                W_w = H_w
                # 重塑为 2D 特征图: (B, C, H, W)
                clip_feat_2d = clip_seq.reshape(B_f, H_w, W_w, C_f).permute(0, 3, 1, 2).float()
                fused_feat = self.clip_fusion(clip_feat_2d)  # (B, dim, H, W)
                # 展平为序列: (B, dim, N_patches)
                fused_feat = fused_feat.reshape(B_f, self.dim, -1)
                fused_feat = fused_feat.permute(0, 2, 1)     # (B, N_f, dim)

                # 对齐序列长度（适配器的 patch token 数量）
                target_len = x.shape[1] - 1
                if N_f > target_len:
                    fused_feat = fused_feat[:, :target_len, :]
                elif N_f < target_len:
                    pad = torch.zeros(B_f, target_len - N_f, self.dim, device=x.device)
                    fused_feat = torch.cat([fused_feat, pad], dim=1)

                # 加到适配器的 patch token 上（保留 CLS token）
                x[:, 1:] = x[:, 1:] + fused_feat

        return x, attn_weights


# ========== 全局分支适配器 ==========
class PlainAdapter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.dim = config.adapter_dim
        self.num_heads = config.adapter_heads
        self.num_layers = config.adapter_layers

        self.patch_embed = nn.Conv2d(3, self.dim, kernel_size=16, stride=16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.dim))
        num_patches = (config.adapter_img_size // 16) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, self.dim))

        self.layers = nn.ModuleList([
            AdapterBlock(self.dim, self.num_heads, config, i)
            for i in range(self.num_layers)
        ])

        self.norm = LayerNorm(self.dim)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _embed(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)   # (B, N, dim)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        return x

    def forward(self, x, clip_features=None):
        x = self._embed(x)
        for layer in self.layers:
            x, _ = layer(x, clip_features)
        x = self.norm(x)
        return x[:, 0]   # CLS token 输出


# ========== CLIP 特征提取器（保证输出 B, L, C） ==========
class CLIPFeatureExtractor(nn.Module):
    def __init__(self, clip_model, config):
        super().__init__()
        self.clip_model = clip_model
        self.config = config
        self.features = {}
        self._register_hooks()

    def _register_hooks(self):
        visual_transformer = self.clip_model.visual.transformer
        all_layers = self.config.clip_interaction_layers
        for layer_idx in all_layers:
            if layer_idx < len(visual_transformer.resblocks):
                def hook_fn(module, input, output, idx=layer_idx):
                    # output 形状可能是 (L, B, C)，我们需要统一为 (B, L, C)
                    if output.dim() == 3 and output.size(0) > output.size(1) and output.size(2) > output.size(1):
                        # 推测原始是 (L, B, C)
                        output = output.permute(1, 0, 2)
                    self.features[idx] = output
                visual_transformer.resblocks[layer_idx].register_forward_hook(hook_fn)

    def extract_features(self, x, extract_layers=None):
        self.features = {}
        with torch.no_grad():
            _ = self.clip_model.encode_image(x)
        extracted = {}
        if extract_layers:
            for layer in extract_layers:
                if layer in self.features:
                    # 此时 features[layer] 已确保为 (B, L, C)
                    extracted[layer] = self.features[layer].type(x.dtype)
        return extracted


# ========== 主模型 ==========
class ForensicModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.device = config.device

        self.clip_model, _ = clip.load(config.clip_model_name, device=config.device)
        self.clip_model = self.clip_model.float()
        for p in self.clip_model.parameters():
            p.requires_grad = False

        self.clip_extractor = CLIPFeatureExtractor(self.clip_model, config)
        self.adapter = PlainAdapter(config)

        self.classifier = nn.Sequential(
            nn.Linear(config.adapter_dim, 512),
            nn.GELU(),
            nn.Linear(512, 2)
        )

        self._setup_parameters()
        self._print_parameter_stats()

    def _setup_parameters(self):
        # CLIP 永久冻结
        for p in self.clip_model.parameters():
            p.requires_grad = False

        use_asr = self.config.use_asr
        train_fusion = self.config.train_fusion_layers
        train_adapter = self.config.train_adapter_base

        # 适配器参数
        for name, param in self.adapter.named_parameters():
            if use_asr:
                # ASR 模式：只训练 ASR 门控融合部分，其余全部冻结
                if 'gate_mlp' in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False
            else:
                # 正常模式：按原开关控制
                if 'clip_fusion' in name:
                    param.requires_grad = train_fusion
                else:
                    param.requires_grad = train_adapter

        # 分类头
        for param in self.classifier.parameters():
            if use_asr:
                param.requires_grad = True      # 始终训练
            else:
                param.requires_grad = train_adapter

    def _print_parameter_stats(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        print("\n" + "="*60)
        print(f"模型参数统计: 总参数 {trainable+frozen:,} | 可训练 {trainable:,} | 冻结 {frozen:,}")
        if self.config.use_asr:
            print("当前模式: ASR 启用，仅训练 ASR 分支 + 分类头")
        else:
            print(f"当前模式: ASR 禁用，特征融合层可训练: {self.config.train_fusion_layers}, "
                  f"适配器(含分类头)可训练: {self.config.train_adapter_base}")
        print("="*60 + "\n")

    def forward(self, images, labels=None, training=True):
        if not training:
            img_256 = F.interpolate(images, size=(256, 256), mode='bilinear', align_corners=False)
            img_224 = F.interpolate(images, size=(224, 224), mode='bilinear', align_corners=False)
            with torch.no_grad():
                clip_feat = self.clip_extractor.extract_features(
                    img_224, extract_layers=self.config.clip_interaction_layers
                )
            feats = self.adapter(img_256, clip_feat)
            logits = self.classifier(feats)
            probs = F.softmax(logits, dim=1)
            return {'logits': logits, 'probs': probs}

        # 训练阶段
        img_256 = F.interpolate(images, size=(256, 256), mode='bilinear', align_corners=False)
        img_224 = F.interpolate(images, size=(224, 224), mode='bilinear', align_corners=False)

        with torch.no_grad():
            clip_feat = self.clip_extractor.extract_features(
                img_224, extract_layers=self.config.clip_interaction_layers
            )

        feats = self.adapter(img_256, clip_feat)
        logits = self.classifier(feats)
        probs = F.softmax(logits, dim=1)

        if labels is not None:
            loss = F.cross_entropy(logits, labels)
            return {'loss': loss, 'logits': logits, 'probs': probs}
        else:
            return {'logits': logits, 'probs': probs}