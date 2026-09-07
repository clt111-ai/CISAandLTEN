# config.py
import torch
import os


class Config:
    # 数据集配置（与原项目保持一致）
    train_fake_dirs = [
        "/root/autodl-tmp/FF1/FAKE/Deepfakes/c23/frames",
        "/root/autodl-tmp/FF1/FAKE/Face2Face/c23/frames",
        "/root/autodl-tmp/FF1/FAKE/FaceSwap/c23/frames",
        "/root/autodl-tmp/FF1/FAKE/NeuralTextures/c23/frames",
    ]

    train_real_dirs = [
        "/root/autodl-tmp/FF1/REAL/actors/c23/frames",
        "/root/autodl-tmp/FF1/REAL/youtube/c23/frames",
    ]

    # 测试数据集配置（支持多个测试集，每个测试集包含真实图片和虚假图片目录）
    test_datasets = [
        {
            "name": "CDFv2",
            "real_dir": ["/root/autodl-tmp/CDFv2total/real"],
            "fake_dir": ["/root/autodl-tmp/CDFv2total/fake"],
        },
        {
            "name": "DFDC",
            "real_dir": ["/root/autodl-tmp/DFDCtotal/real"],
            "fake_dir": ["/root/autodl-tmp/DFDCtotal/fake"],
        },
        {
            "name": "DFDCP",
            "real_dir": ["/root/autodl-tmp/DFDCP/REAL/frames"],
            "fake_dir": [
                "/root/autodl-tmp/DFDCP/A/frames",
                "/root/autodl-tmp/DFDCP/B/frames"
            ],
        },
        {
            "name": "WDF",
            "real_dir": ["/root/autodl-tmp/WDF/WDFtotal/real"],
            "fake_dir": ["/root/autodl-tmp/WDF/WDFtotal/fake"],
        },
        # 可继续添加更多测试集
    ]

    train_sample_ratio = 0.3
    test_sample_ratio = 1
    recursive_search = True

    # 训练参数
    batch_size = 16
    test_batch_size = 48
    num_workers = 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lr = 0.00005
    weight_decay = 0.0005
    epochs = 1
    save_dir = "./asr_output0"          # 权重保存目录

    # 图像尺寸
    clip_img_size = 224
    adapter_img_size = 256

    # 模型结构
    clip_model_name = "ViT-L/14"
    adapter_layers = 8
    adapter_heads = 4
    adapter_dim = 64
    adapter_output_dim = 64            # 分类头内部维度（保留）
    clip_interaction_layers = [1, 8, 16, 22]   # CLIP 特征注入层

    # 可训练部分开关（仅在 use_asr=False 时生效）
    train_fusion_layers = True          # 特征融合层 (clip_fusion)
    train_adapter_base = True           # 适配器本身（包括注意力层、MLP）

    # ---------- ASR 控制按钮 ----------
    # True:  训练阶段只训练 ASR 分支(gate_mlp) + 分类头，推理阶段启用 ASR
    # False: 完全禁用 ASR，训练按原逻辑（train_fusion_layers / train_adapter_base）
    use_asr = True

    # ASR 超参数（仅当 use_asr=True 时生效）
    asr_beta = 3.0                     # 压制强度
    asr_tau = 0.1                      # 反注意力温度系数

    def __init__(self):
        os.makedirs(self.save_dir, exist_ok=True)


if __name__ == "__main__":
    config = Config()
    print("========== 当前配置 ==========")
    for attr in dir(config):
        if not attr.startswith("__") and not callable(getattr(config, attr)):
            print(f"{attr}: {getattr(config, attr)}")
    print("==============================")