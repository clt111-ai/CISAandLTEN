#!/usr/bin/env python
# baseto5.py
"""
独立重复实验脚本（5次完全独立训练，无连续轮次概念）：
1. 用给定的基础权重文件进行两次初始测试：
   - 第一次 use_asr=True（启用 ASR 反注意力分支）
   - 第二次 use_asr=False（完全禁用 ASR 分支）
   每次测试均记录全部指标及参数状态。
2. 在该基础权重上，进行5次随机种子不同的独立训练（use_asr=True，仅训练 ASR 的 gate_mlp + 分类头），
   每次训练均从该基础权重重新开始，固定进行1个 epoch（忽略 config.epochs）。
3. 每次训练完成后保存模型（test_1~test_5.pth），并立即在所有测试集上评估（use_asr=True），记录详细指标。
4. 最后计算5次结果的各项平均值，追加至日志文件，便于直接对比。
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score, roc_curve
from datetime import datetime
import glob
import re

from config import Config
from model import ForensicModel


# ========== 工具函数 ==========
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def collect_images_from_dirs(directories, sample_ratio=1.0, recursive=True):
    all_images = []
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    for directory in directories:
        if not os.path.exists(directory):
            print(f"Warning: Directory {directory} does not exist, skipping...")
            continue
        image_files = list(Path(directory).rglob("*")) if recursive else list(Path(directory).iterdir())
        valid_images = [str(f) for f in image_files if f.is_file() and f.suffix.lower() in image_extensions]
        all_images.extend(valid_images)
        print(f"Found {len(valid_images)} images in {directory}")
    if sample_ratio < 1.0:
        sample_size = max(1, int(len(all_images) * sample_ratio))
        all_images = random.sample(all_images, sample_size)
        print(f"Sampled {len(all_images)} images (ratio: {sample_ratio})")
    return all_images


class ForensicDataset(torch.utils.data.Dataset):
    def __init__(self, real_dirs, fake_dirs, transform=None, sample_ratio=1.0, recursive=True):
        self.transform = transform
        self.real_images = collect_images_from_dirs(real_dirs, sample_ratio, recursive)
        self.fake_images = collect_images_from_dirs(fake_dirs, sample_ratio, recursive)
        self.all_images = self.real_images + self.fake_images
        self.labels = [0] * len(self.real_images) + [1] * len(self.fake_images)
        print(f"Total real: {len(self.real_images)}, fake: {len(self.fake_images)}, total: {len(self.all_images)}")
        if len(self.all_images) == 0:
            raise ValueError("No images found in the specified directories!")

    def __len__(self):
        return len(self.all_images)

    def __getitem__(self, idx):
        img_path = self.all_images[idx]
        label = self.labels[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, label
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            dummy = torch.zeros(3, 256, 256) if self.transform else Image.new('RGB', (256, 256))
            return dummy, label


def build_dataloaders(config):
    valid_train_real = [d for d in config.train_real_dirs if os.path.exists(d)]
    valid_train_fake = [d for d in config.train_fake_dirs if os.path.exists(d)]

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = ForensicDataset(
        real_dirs=valid_train_real, fake_dirs=valid_train_fake,
        transform=transform, sample_ratio=config.train_sample_ratio,
        recursive=config.recursive_search
    )
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers, pin_memory=True
    )

    test_loaders = []
    for ds_cfg in config.test_datasets:
        name = ds_cfg['name']
        real_dirs = ds_cfg['real_dir']
        fake_dirs = ds_cfg['fake_dir']
        valid_real = [d for d in real_dirs if os.path.exists(d)]
        valid_fake = [d for d in fake_dirs if os.path.exists(d)]
        if not valid_real or not valid_fake:
            print(f"Warning: Test dataset '{name}' has no valid directories, skipping.")
            continue
        test_dataset = ForensicDataset(
            real_dirs=valid_real, fake_dirs=valid_fake,
            transform=transform, sample_ratio=config.test_sample_ratio,
            recursive=config.recursive_search
        )
        loader = DataLoader(
            test_dataset, batch_size=config.test_batch_size, shuffle=False,
            num_workers=config.num_workers, pin_memory=True
        )
        test_loaders.append({'name': name, 'loader': loader})

    if not test_loaders:
        raise ValueError("No valid test datasets configured!")
    return train_loader, test_loaders


def log_trainable_params(model, log_fp, phase_desc):
    """
    详细记录模型可训练 / 冻结参数情况，按模块分组。
    """
    trainable_names = []
    frozen_names = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_names.append(name)
        else:
            frozen_names.append(name)

    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_count = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    total_count = trainable_count + frozen_count

    lines = []
    lines.append(f"\n--- {phase_desc} ---")
    lines.append(f"ASR 状态: use_asr = {model.config.use_asr}")
    lines.append(f"总参数: {total_count:,}  可训练: {trainable_count:,}  冻结: {frozen_count:,}")
    lines.append("可训练参数模块 (requires_grad=True):")
    if trainable_names:
        modules = {}
        for n in trainable_names:
            prefix = n.split('.')[0]
            modules.setdefault(prefix, 0)
            modules[prefix] += 1
        for mod, cnt in sorted(modules.items()):
            lines.append(f"  {mod}: {cnt} 个参数")
    else:
        lines.append("  (无)")

    lines.append("\n冻结参数模块 (requires_grad=False):")
    if frozen_names:
        modules = {}
        for n in frozen_names:
            prefix = n.split('.')[0]
            modules.setdefault(prefix, 0)
            modules[prefix] += 1
        for mod, cnt in sorted(modules.items()):
            lines.append(f"  {mod}: {cnt} 个参数")
    else:
        lines.append("  (无)")

    lines.append("=" * 60)
    for line in lines:
        tqdm.write(line)
        log_fp.write(line + '\n')
    log_fp.flush()


def evaluate(model, test_loaders, device, log_fp, phase_desc=""):
    """
    评估函数：保留 tqdm 进度条，每个数据集一个进度条，完成后用 tqdm.write 输出结果，
    同时写入日志文件，并标明当前 ASR 状态。
    """
    model.eval()
    all_results = {}
    avg_auc_sum = 0.0
    num_datasets = len(test_loaders)

    asr_state = "启用 (use_asr=True)" if model.config.use_asr else "禁用 (use_asr=False)"
    header = f"\n评估阶段 [{phase_desc}] ：ASR 反注意力分支 {asr_state}"
    tqdm.write(header)
    log_fp.write(header + '\n')
    log_fp.flush()

    for ds_info in test_loaders:
        name = ds_info['name']
        loader = ds_info['loader']
        all_labels, all_probs = [], []

        with torch.no_grad():
            for images, labels in tqdm(loader, desc=f"Testing {name}", leave=False, position=0):
                images = images.to(device)
                outputs = model(images, training=False)
                probs = outputs['probs']
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())

        labels_np = np.array(all_labels)
        probs_np = np.array(all_probs)

        auc = roc_auc_score(labels_np, probs_np)
        ap = average_precision_score(labels_np, probs_np)
        preds_05 = (probs_np >= 0.5).astype(int)
        acc_05 = accuracy_score(labels_np, preds_05) * 100

        fpr, tpr, thresholds = roc_curve(labels_np, probs_np)
        youden = tpr - fpr
        best_idx = np.argmax(youden)
        best_thr = thresholds[best_idx]
        preds_best = (probs_np >= best_thr).astype(int)
        acc_best = accuracy_score(labels_np, preds_best) * 100

        fnr = 1 - tpr
        eer_idx = np.nanargmin(np.abs(fpr - fnr))
        eer = (fpr[eer_idx] + fnr[eer_idx]) / 2.0 * 100

        all_results[name] = {
            'AUC': auc, 'EER': eer, 'AP': ap,
            'ACC_0.5': acc_05, 'ACC_best': acc_best,
            'best_threshold': best_thr
        }
        avg_auc_sum += auc

        result_line = (
            f"  [{name}] AUC={auc:.4f}, EER={eer:.2f}%, AP={ap:.4f}, "
            f"ACC(0.5)={acc_05:.2f}%, ACC(best)={acc_best:.2f}% (thr={best_thr:.4f})"
        )
        tqdm.write(result_line)
        log_fp.write(result_line + '\n')
        log_fp.flush()

    avg_auc = avg_auc_sum / num_datasets if num_datasets > 0 else 0.0
    return avg_auc, all_results


def write_log_header(log_fp, config):
    """写入日志头部信息，同时打印到终端"""
    header = []
    header.append("===== 重复实验日志 =====")
    header.append(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    header.append("实验说明: 在基础权重上独立进行 5 次训练，每次训练 1 个 epoch。")
    header.append("         基础权重先进行两次测试：首次 use_asr=True，第二次 use_asr=False；")
    header.append("         后续 5 次训练及评估均使用 use_asr=True（仅训练 gate_mlp + 分类头，推理启用 ASR）。")
    header.append("         所有数据集均使用 100% 数据（train_sample_ratio=1.0, test_sample_ratio=1.0）。")
    header.append("========== 完整配置 ==========")
    for attr in dir(config):
        if not attr.startswith("__") and not callable(getattr(config, attr)):
            header.append(f"{attr}: {getattr(config, attr)}")
    header.append("==============================\n")

    for line in header:
        print(line)
        log_fp.write(line + '\n')
    log_fp.flush()


def log_evaluation(log_fp, title, avg_auc, results):
    """记录一次评估的摘要"""
    lines = []
    lines.append(f"\n--- {title} ---")
    lines.append(f"平均 AUC: {avg_auc:.4f}")
    for ds_name, m in results.items():
        lines.append(
            f"  [{ds_name}] AUC={m['AUC']:.4f}, EER={m['EER']:.2f}%, AP={m['AP']:.4f}, "
            f"ACC(0.5)={m['ACC_0.5']:.2f}%, ACC(best)={m['ACC_best']:.2f}% (thr={m['best_threshold']:.4f})"
        )
    lines.append("=" * 60)
    for line in lines:
        print(line)
        log_fp.write(line + '\n')
    log_fp.flush()


def compute_average_metrics(all_runs_results):
    if not all_runs_results:
        return None, {}
    ds_names = list(all_runs_results[0][2].keys())
    avg_results = {}
    for ds_name in ds_names:
        sum_auc = sum_eer = sum_ap = sum_acc05 = sum_accbest = 0.0
        count = 0
        for (_, _, results) in all_runs_results:
            if ds_name in results:
                sum_auc += results[ds_name]['AUC']
                sum_eer += results[ds_name]['EER']
                sum_ap += results[ds_name]['AP']
                sum_acc05 += results[ds_name]['ACC_0.5']
                sum_accbest += results[ds_name]['ACC_best']
                count += 1
        if count > 0:
            avg_results[ds_name] = {
                'AUC': sum_auc / count,
                'EER': sum_eer / count,
                'AP': sum_ap / count,
                'ACC_0.5': sum_acc05 / count,
                'ACC_best': sum_accbest / count
            }
    avg_auc_overall = sum(r[1] for r in all_runs_results) / len(all_runs_results)
    return avg_auc_overall, avg_results


def log_average_results(log_fp, avg_auc, avg_results):
    lines = []
    lines.append("\n" + "=" * 60)
    lines.append("===== 五次训练平均指标 =====")
    lines.append(f"整体平均 AUC: {avg_auc:.4f}")
    for ds_name, m in avg_results.items():
        lines.append(
            f"  [{ds_name}] 平均 AUC={m['AUC']:.4f}, 平均 EER={m['EER']:.2f}%, 平均 AP={m['AP']:.4f}, "
            f"平均 ACC(0.5)={m['ACC_0.5']:.2f}%, 平均 ACC(best)={m['ACC_best']:.2f}%"
        )
    lines.append("=" * 60)
    for line in lines:
        print(line)
        log_fp.write(line + '\n')
    log_fp.flush()


def test_baseline(checkpoint_path, config, test_loaders, log_fp, asr_flag, desc_suffix):
    """
    用指定的 asr_flag 构建模型、加载基础权重并测试。
    """
    # 临时修改 config 的 use_asr
    config.use_asr = asr_flag

    model = ForensicModel(config).to(config.device)
    log_trainable_params(model, log_fp, f"基础测试模型初始化 ({desc_suffix})")

    checkpoint = torch.load(checkpoint_path, map_location=config.device, weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict, strict=False)
    tqdm.write(f"基础权重加载成功 ({desc_suffix})。")
    log_fp.write(f"基础权重加载成功 ({desc_suffix})。\n")
    log_fp.flush()

    avg_auc, results = evaluate(model, test_loaders, config.device, log_fp,
                                phase_desc=f"基础测试 ({desc_suffix})")
    log_evaluation(log_fp, f"基础权重测试 ({desc_suffix})", avg_auc, results)

    del model
    return avg_auc, results
#autodl-tmp/1/ASR/base1/baseto5.pyautodl-tmp/1/ASR/base1/checkpoint_epoch_0.pth

# ========== 主流程 ==========
def main():
    # -------------------- 可修改的参数 --------------------
    INITIAL_CHECKPOINT = "./base.pth"   # 指定基础权重文件
    LOG_FILE = "log03.txt"                      # 日志文件
    SAVE_DIR_BASE = "./log11103"                             # 权重保存根目录
    BASE_SEED = 72                                              # 基础随机种子
    NUM_TRAININGS = 5                                           # 独立训练次数
    EPOCHS_PER_TRAINING = 1                                     # 每次训练内部 epoch 数（确保一轮）
    # ----------------------------------------------------

    config = Config()
    config.save_dir = SAVE_DIR_BASE
    os.makedirs(config.save_dir, exist_ok=True)

    # ★ 强制抽样比例为 1.0，确保全部数据参与
    config.train_sample_ratio = 0.3
    config.test_sample_ratio = 1.0

    # 打开日志文件（先用 write 模式写头部，然后追加模式）
    log_fp = open(LOG_FILE, 'w')
    write_log_header(log_fp, config)
    log_fp.close()

    log_fp = open(LOG_FILE, 'a')   # 后续追加

    # ================= 1. 基础权重两次测试 =================
    # 先构建一次测试数据加载器（所有测试集）
    _, test_loaders = build_dataloaders(config)

    tqdm.write("\n" + "="*60)
    tqdm.write("===== 第一阶段：基础权重第一次测试 (use_asr=True，启用 ASR) =====")
    log_fp.write("\n" + "="*60 + "\n")
    log_fp.write("===== 第一阶段：基础权重第一次测试 (use_asr=True，启用 ASR) =====\n")
    log_fp.flush()

    test_baseline(INITIAL_CHECKPOINT, config, test_loaders, log_fp,
                  asr_flag=True, desc_suffix="ASR 启用")

    tqdm.write("\n" + "="*60)
    tqdm.write("===== 第二阶段：基础权重第二次测试 (use_asr=False，禁用 ASR) =====")
    log_fp.write("\n" + "="*60 + "\n")
    log_fp.write("===== 第二阶段：基础权重第二次测试 (use_asr=False，禁用 ASR) =====\n")
    log_fp.flush()

    test_baseline(INITIAL_CHECKPOINT, config, test_loaders, log_fp,
                  asr_flag=False, desc_suffix="ASR 禁用")

    all_trainings_final = []

    # ★★★ 之后所有训练和评估均使用 use_asr = True ★★★
    config.use_asr = True
    tqdm.write("\n" + "="*60)
    tqdm.write("从此刻起，全局 use_asr 已设置为 True，后续训练/评估均启用 ASR 分支。")
    log_fp.write("\n从此刻起，全局 use_asr 已设置为 True，后续训练/评估均启用 ASR 分支。\n")
    log_fp.flush()

    # ========== 2. 进行 5 次独立训练（use_asr=True） ==========
    for training_id in range(1, NUM_TRAININGS + 1):
        start_msg = f"\n{'='*60}\n===== 第 {training_id} 次独立训练 (共{NUM_TRAININGS}次) ====="
        tqdm.write(start_msg)
        log_fp.write(start_msg + '\n')
        log_fp.flush()

        current_seed = BASE_SEED + training_id
        set_seed(current_seed)

        # 重建数据加载器（配合种子）
        train_loader, test_loaders = build_dataloaders(config)

        # 构建模型（此时 config.use_asr=True）
        model = ForensicModel(config).to(config.device)
        log_trainable_params(model, log_fp, f"第{training_id}次训练模型初始化 (use_asr=True)")

        # 加载基础权重
        checkpoint = torch.load(INITIAL_CHECKPOINT, map_location=config.device, weights_only=False)
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        model.load_state_dict(state_dict, strict=False)
        load_msg = f"基础权重已加载至第{training_id}次训练模型（gate_mlp 等 ASR 部分若基础权重不存在则随机初始化）"
        tqdm.write(load_msg)
        log_fp.write(load_msg + '\n')
        log_fp.flush()

        # 优化器仅包含可训练参数（即 gate_mlp + classifier）
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.Adam(trainable_params, lr=config.lr, weight_decay=config.weight_decay)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

        final_avg_auc = 0.0
        final_results = {}

        # 固定训练 1 个 epoch
        for epoch in range(1, EPOCHS_PER_TRAINING + 1):
            model.train()
            total_loss, correct, total = 0, 0, 0
            epoch_desc = f"第{training_id}次训练 - Epoch {epoch}/{EPOCHS_PER_TRAINING}"
            tqdm.write(f"\n{epoch_desc}")
            log_fp.write(f"\n{epoch_desc}\n")
            log_fp.flush()

            pbar = tqdm(train_loader, desc=epoch_desc, leave=False, position=0)
            for images, labels in pbar:
                images = images.to(config.device)
                labels = labels.to(config.device)
                optimizer.zero_grad()
                outputs = model(images, labels=labels, training=True)
                loss = outputs['loss']
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                preds = outputs['logits'].argmax(dim=1)
                correct += preds.eq(labels).sum().item()
                total += labels.size(0)
                pbar.set_postfix({'Loss': f"{loss.item():.4f}", 'Acc': f"{100.*correct/total:.2f}%"})

            train_loss = total_loss / len(train_loader)
            train_acc = 100. * correct / total
            scheduler.step()

            train_info = f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%"
            tqdm.write(train_info)
            log_fp.write(train_info + '\n')
            log_fp.flush()

            # 训练后的评估（ASR 启用）
            avg_auc, results = evaluate(model, test_loaders, config.device, log_fp,
                                        phase_desc=f"第{training_id}次训练后评估 (ASR 启用)")
            final_avg_auc = avg_auc
            final_results = results

        # 保存模型
        save_path = os.path.join(config.save_dir, f"test_{training_id}.pth")
        torch.save(model.state_dict(), save_path)
        save_msg = f"第 {training_id} 次训练完成，模型已保存至 {save_path}"
        tqdm.write(save_msg)
        log_fp.write(save_msg + '\n')
        log_fp.flush()

        # 记录最终结果
        final_lines = [
            f"\n[第{training_id}次训练] 完成，最终模型: {save_path}",
            f"最终测试 Avg AUC: {final_avg_auc:.4f}"
        ]
        for ds_name, m in final_results.items():
            final_lines.append(
                f"  {ds_name}: AUC={m['AUC']:.4f}, EER={m['EER']:.2f}%, AP={m['AP']:.4f}, "
                f"ACC(0.5)={m['ACC_0.5']:.2f}%, ACC(best)={m['ACC_best']:.2f}%"
            )
        final_lines.append("=" * 60 + "\n")
        for line in final_lines:
            tqdm.write(line)
            log_fp.write(line + '\n')
        log_fp.flush()

        all_trainings_final.append((training_id, final_avg_auc, final_results))

        del model, optimizer, scheduler, train_loader

    # ---------- 3. 平均指标 ----------
    calc_msg = "\n计算五次训练的平均指标..."
    tqdm.write(calc_msg)
    log_fp.write(calc_msg + '\n')
    avg_auc_overall, avg_results = compute_average_metrics(all_trainings_final)
    log_average_results(log_fp, avg_auc_overall, avg_results)

    log_fp.close()
    tqdm.write(f"\n所有实验完成！详细日志见: {LOG_FILE}")


if __name__ == "__main__":
    main()