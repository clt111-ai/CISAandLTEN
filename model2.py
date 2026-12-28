# model.py
import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import clip


class LayerNorm(nn.LayerNorm):
    def forward(self, x):
        orig = x.dtype
        return super().forward(x.type(torch.float32)).type(orig)


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.act = QuickGELU()
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class LoRALinear(nn.Module):
    def __init__(self, base_linear, rank, alpha=1.0):
        super().__init__()
        self.base = base_linear
        self.rank = rank
        self.alpha = alpha
        in_dim, out_dim = base_linear.in_features, base_linear.out_features
        self.A = nn.Parameter(torch.zeros(in_dim, rank))
        self.B = nn.Parameter(torch.zeros(rank, out_dim))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x):
        return self.base(x) + (x @ self.A) @ self.B * (self.alpha / self.rank)

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias


class AdapterBlock(nn.Module):
    def __init__(self, dim, num_heads, config, layer_idx):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.config = config
        self.layer_idx = layer_idx

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.norm1 = LayerNorm(dim)
        self.mlp = MLP(dim)
        self.norm2 = LayerNorm(dim)

        self.beta = config.asr_beta
        self.tau = config.asr_tau

        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * self.head_dim, self.head_dim),
            nn.GELU(),
            nn.Linear(self.head_dim, self.head_dim),
            nn.Sigmoid()
        )

        if layer_idx in [0, 2, 4, 6]:
            self.clip_fusion = nn.Sequential(nn.Conv2d(1024, dim, 1), nn.GELU())
        else:
            self.clip_fusion = None

    def _attention(self, x):
        B, T, C = x.shape
        H, d = self.num_heads, self.head_dim

        q = self.q_proj(x).reshape(B, T, H, d).permute(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, T, H, d).permute(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, H, d).permute(0, 2, 1, 3)

        attn = torch.clamp(torch.matmul(q, k.transpose(-2, -1)) * (d ** -0.5), -50.0, 50.0)
        A = F.softmax(attn, dim=-1)
        O_base = torch.matmul(A, v)

        if self.config.use_asr:
            s = F.softmax(A[:, :, 0, 1:], dim=-1)

            # 开关1: Gamma 压制
            if getattr(self.config, 'use_gamma', True):
                gp = torch.exp(-self.beta * s)
                gc = torch.ones(B, H, 1, device=x.device)
                G = torch.cat([gc, gp], dim=-1)
                if self.training and getattr(self.config, 'use_shuffle', True):
                    G = G[:, torch.randperm(H, device=x.device), :]
                v_t = v * G.unsqueeze(-1)
            else:
                v_t = v

            # 开关2: 反注意力
            if getattr(self.config, 'use_inv_attn', True):
                inv = torch.clamp(-attn * self.tau, -50.0, 50.0)
                A_inv = F.softmax(inv, dim=-1)
            else:
                A_inv = A
            O_micro = torch.matmul(A_inv, v_t)

            # 开关3: 门控
            if getattr(self.config, 'use_gate', True):
                comb = torch.cat([O_base, O_micro], dim=-1)
                g = self.gate_mlp(comb.reshape(B * H, T, 2 * d)).reshape(B, H, T, d)
                O_final = O_base + g * O_micro
            else:
                O_final = O_base + O_micro
        else:
            O_final = O_base

        out = self.out_proj(O_final.permute(0, 2, 1, 3).reshape(B, T, C))
        return out, A

    def forward(self, x, clip_features=None):
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = x + self._attention(self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))

        if self.clip_fusion is not None and clip_features is not None:
            clip_i = self.config.clip_interaction_layers[[0, 2, 4, 6].index(self.layer_idx)]
            if clip_i in clip_features:
                seq = clip_features[clip_i]
                if seq.shape[1] - 1 == int(math.sqrt(seq.shape[1] - 1)) ** 2:
                    seq = seq[:, 1:, :]
                B_f, N_f, C_f = seq.shape
                H_w = int(math.sqrt(N_f))
                feat = seq.reshape(B_f, H_w, H_w, C_f).permute(0, 3, 1, 2).float()
                feat = self.clip_fusion(feat).reshape(B_f, self.dim, -1).permute(0, 2, 1)
                tgt = x.shape[1] - 1
                if N_f > tgt:
                    feat = feat[:, :tgt, :]
                elif N_f < tgt:
                    feat = torch.cat([feat, torch.zeros(B_f, tgt - N_f, self.dim, device=x.device)], 1)
                x[:, 1:] = x[:, 1:] + feat
        return x, None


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
            AdapterBlock(self.dim, self.num_heads, config, i) for i in range(self.num_layers)
        ])
        self.norm = LayerNorm(self.dim)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x, clip_features=None):
        B = x.shape[0]
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1) + self.pos_embed
        for layer in self.layers:
            x, _ = layer(x, clip_features)
        return self.norm(x)[:, 0]


class CLIPFeatureExtractor(nn.Module):
    def __init__(self, clip_model, config):
        super().__init__()
        self.clip_model = clip_model
        self.config = config
        self.features = {}
        vt = clip_model.visual.transformer
        for layer_idx in config.clip_interaction_layers:
            if layer_idx < len(vt.resblocks):
                def fn(m, inp, out, idx=layer_idx):
                    if out.dim() == 3 and out.size(0) > out.size(1) and out.size(2) > out.size(1):
                        out = out.permute(1, 0, 2)
                    self.features[idx] = out
                vt.resblocks[layer_idx].register_forward_hook(fn)

    def extract_features(self, x, extract_layers=None):
        self.features = {}
        with torch.no_grad():
            _ = self.clip_model.encode_image(x)
        return {k: self.features[k].type(x.dtype) for k in (extract_layers or []) if k in self.features}


class LTCN(nn.Module):
    def __init__(self, ltcn_lambda=1.0):
        super().__init__()
        self.ltcn_lambda = ltcn_lambda
        self.generator = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(True),
            nn.Conv2d(16, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(True),
            nn.Conv2d(16, 3, 3, padding=1), nn.BatchNorm2d(3)
        )
        for m in self.generator:
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0, 0.005)
                nn.init.zeros_(m.bias)

    def forward(self, x, lambda_val=None):
        if lambda_val is None:
            lambda_val = self.ltcn_lambda
        res = torch.tanh(torch.clamp(self.generator(x), -0.1, 0.1))
        if isinstance(lambda_val, torch.Tensor):
            while lambda_val.dim() < 4:
                lambda_val = lambda_val.unsqueeze(-1)
        return torch.clamp(x + res * lambda_val, -3.0, 3.0)


def compute_coherence(x):
    xg = x.mean(1, keepdim=True) if x.shape[1] == 3 else x
    sx = nn.Conv2d(1, 1, 3, padding=1, bias=False).to(x.device, x.dtype)
    sy = nn.Conv2d(1, 1, 3, padding=1, bias=False).to(x.device, x.dtype)
    sx.weight.data = torch.tensor([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], dtype=x.dtype, device=x.device)
    sy.weight.data = torch.tensor([[[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]]], dtype=x.dtype, device=x.device)
    for p in list(sx.parameters()) + list(sy.parameters()):
        p.requires_grad = False
    gx, gy = sx(xg), sy(xg)
    eps = 1e-6
    mag = torch.sqrt(gx ** 2 + gy ** 2 + eps)
    ux = F.avg_pool2d(gx / mag, 5, 1, 2)
    uy = F.avg_pool2d(gy / mag, 5, 1, 2)
    return torch.sqrt(ux ** 2 + uy ** 2 + eps).mean(dim=[2, 3])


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
            nn.Linear(config.adapter_dim, 512), nn.GELU(), nn.Linear(512, 2)
        )
        self.ltcn = None
        self._setup_parameters()

    def _setup_parameters(self):
        for p in self.clip_model.parameters():
            p.requires_grad = False
        for name, p in self.adapter.named_parameters():
            if any(x in name for x in ['.A', '.B']):
                continue
            if self.config.use_asr:
                p.requires_grad = 'gate_mlp' in name
            else:
                p.requires_grad = (self.config.train_fusion_layers if 'clip_fusion' in name
                                   else self.config.train_adapter_base)
        for p in self.classifier.parameters():
            p.requires_grad = True
        if self.ltcn is not None:
            for p in self.ltcn.parameters():
                p.requires_grad = True

    def freeze_for_stage3(self):
        """Stage3: 冻结 CISA/门控/adapter，只训 LoRA + 分类头 + LTCN"""
        for p in self.adapter.parameters():
            p.requires_grad = False
        for n, p in self.adapter.named_parameters():
            if '.A' in n or '.B' in n:
                p.requires_grad = True
        for p in self.classifier.parameters():
            p.requires_grad = True
        if self.ltcn is not None:
            for p in self.ltcn.parameters():
                p.requires_grad = True

    def _print_parameter_stats(self, stage=''):
        tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        tot = sum(p.numel() for p in self.parameters())
        print("\n" + "=" * 64)
        print(f"[{stage or 'model'}] 总参数 {tot:,} | 可训练 {tr:,} | 冻结 {tot - tr:,}")
        print(f"  use_asr={self.config.use_asr}, use_gate={getattr(self.config, 'use_gate', True)}")
        lora = [p for n, p in self.adapter.named_parameters() if '.A' in n or '.B' in n]
        print(f"  LoRA 张量数: {len(lora)}")
        if self.ltcn:
            lt = sum(p.numel() for p in self.ltcn.parameters() if p.requires_grad)
            print(f"  LTCN: on (可训练 {lt:,}), λ={getattr(self.config, 'ltcn_lambdas', '?')}")
        else:
            print("  LTCN: off")
        print("=" * 64 + "\n")

    def forward(self, images, labels=None, training=True):
        images = torch.clamp(torch.nan_to_num(images, 0.0, 0.0, 0.0), -3.0, 3.0)
        img_256 = F.interpolate(images, (256, 256), mode='bilinear', align_corners=False)
        img_224 = F.interpolate(images, (224, 224), mode='bilinear', align_corners=False)
        clip_feat = self.clip_extractor.extract_features(
            img_224, extract_layers=self.config.clip_interaction_layers)
        feats = self.adapter(img_256, clip_feat)
        logits = self.classifier(feats)
        probs = F.softmax(logits, dim=1)
        if labels is not None:
            return {'loss': F.cross_entropy(logits, labels), 'logits': logits, 'probs': probs}
        return {'logits': logits, 'probs': probs}

    def inject_lora(self, rank, alpha):
        for block in self.adapter.layers:
            if not isinstance(block.mlp.fc1, LoRALinear):
                block.mlp.fc1 = LoRALinear(block.mlp.fc1, rank, alpha)
            if not isinstance(block.mlp.fc2, LoRALinear):
                block.mlp.fc2 = LoRALinear(block.mlp.fc2, rank, alpha)
        self.freeze_for_stage3()
        self.to(self.device)

    def get_trainable_params(self, group='main'):
        if group == 'ltcn':
            return [p for p in (self.ltcn.parameters() if self.ltcn else []) if p.requires_grad]
        return [p for n, p in self.named_parameters() if 'ltcn' not in n and p.requires_grad]


def load_base_checkpoint(model, ckpt_path, device):
    """加载 base.pth 并报告匹配情况"""
    if not os.path.exists(ckpt_path):
        return {'ok': False, 'error': f'file not found: {ckpt_path}'}
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt.get('model_state_dict', ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    return {
        'ok': True,
        'n_missing': len(missing),
        'n_unexpected': len(unexpected),
        'missing_keys': list(missing)[:10],
        'unexpected_keys': list(unexpected)[:10],
    }