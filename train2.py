# train.py
import os, io, random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image, ImageFilter, ImageEnhance
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score, roc_curve

from model import compute_coherence


PERT_PARAM = {
    'CS':   [0.4, 0.3, 0.2, 0.1, 0.0],
    'CC':   [0.85, 0.725, 0.6, 0.475, 0.35],
    'BW':   [16, 32, 48, 64, 80],
    'GNC':  [0.001, 0.002, 0.005, 0.01, 0.05],
    'GB':   [7, 9, 13, 17, 21],
    'JPEG': [2, 3, 4, 5, 6],
}
PERT_DISPLAY = {
    'CS': 'ColorSaturation', 'CC': 'ColorContrast', 'BW': 'Blockwise',
    'GNC': 'GaussianNoise', 'GB': 'GaussianBlur', 'JPEG': 'JPEG',
}
IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}


def get_perturbation_combos():
    return [(t, lv) for t in PERT_PARAM for lv in range(1, 6)]


def _apply(pert_type, level, img):
    p = PERT_PARAM[pert_type][level - 1]
    if pert_type == 'CS':
        return ImageEnhance.Color(img).enhance(p)
    if pert_type == 'CC':
        return ImageEnhance.Contrast(img).enhance(p)
    if pert_type == 'BW':
        arr = np.array(img, dtype=np.float32)
        h, w = arr.shape[:2]
        hb, wb = (h + p - 1) // p, (w + p - 1) // p
        for idx in random.sample(range(hb * wb), max(1, int(hb * wb * 0.3))):
            r, c = idx // wb, idx % wb
            y1, x1 = r * p, c * p
            y2, x2 = min(y1 + p, h), min(x1 + p, w)
            arr[y1:y2, x1:x2] = arr[y1:y2, x1:x2].mean(axis=(0, 1), keepdims=True)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if pert_type == 'GNC':
        arr = np.array(img, dtype=np.float32) / 255.0
        return Image.fromarray((np.clip(arr + np.random.normal(0, p, arr.shape), 0, 1) * 255).astype(np.uint8))
    if pert_type == 'GB':
        if p % 2 == 0:
            p += 1
        return img.filter(ImageFilter.GaussianBlur(radius=(p - 1) / 2))
    if pert_type == 'JPEG':
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=max(5, 100 - p * 10))
        buf.seek(0)
        return Image.open(buf).convert('RGB')


def _collect(dirs, ratio=1.0, recursive=True):
    imgs = []
    for d in dirs:
        if not os.path.exists(d):
            continue
        files = list(Path(d).rglob('*')) if recursive else list(Path(d).iterdir())
        imgs += [str(f) for f in files if f.is_file() and f.suffix.lower() in IMG_EXT]
    if ratio < 1.0:
        imgs = random.sample(imgs, max(1, int(len(imgs) * ratio)))
    return imgs


class ForensicDataset(Dataset):
    def __init__(self, real_dirs, fake_dirs, transform=None, sample_ratio=1.0, recursive=True):
        self.transform = transform
        self.real = _collect(real_dirs, sample_ratio, recursive)
        self.fake = _collect(fake_dirs, sample_ratio, recursive)
        self.imgs = self.real + self.fake
        self.labels = [0] * len(self.real) + [1] * len(self.fake)
        assert self.imgs, "No images found!"

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        try:
            img = Image.open(self.imgs[i]).convert('RGB')
            if self.transform:
                img = self.transform(img)
            return img, self.labels[i]
        except Exception as e:
            print(f"[error] {self.imgs[i]}: {e}")
            return torch.randn(3, 256, 256) * 0.02, self.labels[i]


class RobustnessDataset(Dataset):
    """接收预先采样好的图片列表，31 项共用同一批"""
    def __init__(self, img_paths, labels, transform=None, pert_type=None, level=0):
        assert len(img_paths) == len(labels)
        self.imgs = list(img_paths)
        self.labels = list(labels)
        self.transform = transform
        self.pert_type = pert_type
        self.level = level

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        try:
            img = Image.open(self.imgs[i]).convert('RGB')
            if self.pert_type is not None and self.level > 0:
                img = _apply(self.pert_type, self.level, img)
            if self.transform:
                img = self.transform(img)
            return img, self.labels[i]
        except Exception as e:
            print(f"[error] {self.imgs[i]}: {e}")
            return torch.randn(3, 256, 256) * 0.02, self.labels[i]


class AugForensicDataset(ForensicDataset):
    def __init__(self, *args, aug_ratio=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        n = len(self.imgs)
        combos = get_perturbation_combos()
        self.assignment = {}
        for i, gi in enumerate(random.sample(range(n), int(n * aug_ratio))):
            self.assignment[gi] = combos[i % len(combos)]

    def __getitem__(self, i):
        try:
            img = Image.open(self.imgs[i]).convert('RGB')
            if i in self.assignment:
                pt, lv = self.assignment[i]
                img = _apply(pt, lv, img)
            if self.transform:
                img = self.transform(img)
            return img, self.labels[i]
        except Exception as e:
            print(f"[error] {self.imgs[i]}: {e}")
            return torch.randn(3, 256, 256) * 0.02, self.labels[i]


def build_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def build_train_loader(config, transform, aug_mode=False):
    real = [d for d in config.train_real_dirs if os.path.exists(d)]
    fake = [d for d in config.train_fake_dirs if os.path.exists(d)]
    cls = AugForensicDataset if aug_mode else ForensicDataset
    kw = {'aug_ratio': 0.5} if aug_mode else {}
    ds = cls(real, fake, transform=transform,
             sample_ratio=config.train_sample_ratio,
             recursive=config.recursive_search, **kw)
    return DataLoader(ds, batch_size=config.batch_size, shuffle=True,
                      num_workers=config.num_workers, pin_memory=True, drop_last=True)


def build_eval_loader(ds_cfg, transform, config):
    real = [d for d in ds_cfg['real_dir'] if os.path.exists(d)]
    fake = [d for d in ds_cfg['fake_dir'] if os.path.exists(d)]
    if not real or not fake:
        return None, 0
    ds = ForensicDataset(real, fake, transform=transform,
                         sample_ratio=config.eval_sample_ratio,
                         recursive=config.recursive_search)
    return DataLoader(ds, batch_size=config.test_batch_size, shuffle=False,
                      num_workers=config.num_workers, pin_memory=True), len(ds)


def train_epoch(model, loader, opt_main, opt_ltcn, config, device):
    model.train()
    if model.ltcn:
        model.ltcn.train()
    tot = dict(loss=0.0, loss_cls=0.0, loss_guide=0.0)
    correct = total = 0
    n_pert_target = config.ltcn_perturb_count if (config.use_ltcn and model.ltcn) else 0
    pbar = tqdm(loader, desc="  train", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        B = images.size(0)
        if n_pert_target > 0:
            n_pert = min(n_pert_target, B)
            idx = torch.randperm(B, device=device)[:n_pert]
            x_mixed = images.clone()
            lam = torch.tensor(config.ltcn_lambdas, device=device)
            reps = (B // len(lam)) + 1
            batch_lam = lam.repeat(reps)[:B][torch.randperm(B, device=device)]
            x_mixed[idx] = model.ltcn(images[idx], lambda_val=batch_lam[idx].view(-1, 1, 1, 1))
        else:
            x_mixed = images; idx = None; n_pert = 0

        out = model(x_mixed)
        logits = out['logits']
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            continue
        loss_cls = F.cross_entropy(logits, labels)
        if torch.isnan(loss_cls):
            continue

        retain = (n_pert > 0 and idx is not None and opt_ltcn is not None)
        opt_main.zero_grad()
        if opt_ltcn is not None:
            opt_ltcn.zero_grad()
        loss_cls.backward(retain_graph=retain)
        torch.nn.utils.clip_grad_norm_(model.get_trainable_params('main'), 1.0)
        opt_main.step()

        tot['loss_cls'] += loss_cls.item()
        batch_loss = loss_cls.item()
        loss_guide = torch.tensor(0.0, device=device)

        if opt_ltcn is not None and retain:
            if config.use_coherence_loss:
                opt_ltcn.zero_grad()
                coh = compute_coherence(x_mixed[idx])
                if not torch.isnan(coh).any():
                    loss_guide = -coh.mean()
                    if not torch.isnan(loss_guide):
                        loss_guide.backward()
            torch.nn.utils.clip_grad_norm_(model.get_trainable_params('ltcn'), 1.0)
            opt_ltcn.step()

        tot['loss_guide'] += loss_guide.item()
        tot['loss'] += batch_loss + loss_guide.item()
        preds = logits.argmax(1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()
        pbar.set_postfix({'cls': f"{loss_cls.item():.4f}", 'gd': f"{loss_guide.item():.4f}",
                          'acc': f"{100*correct/total:.2f}%"})

    n = max(len(loader), 1)
    return {'loss': tot['loss'] / n, 'loss_cls': tot['loss_cls'] / n,
            'loss_guide': tot['loss_guide'] / n, 'acc': 100.0 * correct / max(total, 1)}


def evaluate_on_loader(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="  eval", leave=False):
            images = images.to(device)
            out = model(images, training=False)
            probs = torch.nan_to_num(out['probs'], nan=0.5)
            ys.extend(labels.numpy().tolist())
            ps.extend(probs[:, 1].cpu().numpy().tolist())
    y, p = np.array(ys), np.array(ps)
    auc = float(roc_auc_score(y, p))
    ap = float(average_precision_score(y, p))
    fpr, tpr, _ = roc_curve(y, p)
    i = np.nanargmin(np.abs(fpr - (1 - tpr)))
    eer = float((fpr[i] + (1 - tpr[i])) / 2.0 * 100)
    acc = float(accuracy_score(y, (p >= 0.5).astype(int)) * 100)
    return {'AUC': auc, 'EER': eer, 'AP': ap, 'ACC': acc, 'n_samples': int(len(y))}


def evaluate_robustness_31(model, config, transform, device,
                           use_seeds=None, use_levels=None, logger=print):
    """每个 (seed, dataset) 一次性采样 5%，31 项共用这批图"""
    seeds = use_seeds if use_seeds is not None else config.eval_seeds
    levels = use_levels if use_levels is not None else [1, 2, 3, 4, 5]
    pert_types = list(PERT_PARAM.keys())

    per_seed = {}
    for seed in seeds:
        random.seed(seed); np.random.seed(seed)
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        per_seed[seed] = {}
        logger(f"    [sampling seed={seed}]")

        for ds_cfg in config.eval_datasets:
            ds_name = ds_cfg['name']
            real = [d for d in ds_cfg['real_dir'] if os.path.exists(d)]
            fake = [d for d in ds_cfg['fake_dir'] if os.path.exists(d)]
            if not real or not fake:
                continue

            # ★ 一次性采样，整批固定
            real_s = _collect(real, config.eval_sample_ratio, config.recursive_search)
            fake_s = _collect(fake, config.eval_sample_ratio, config.recursive_search)
            img_paths = real_s + fake_s
            lbls = [0] * len(real_s) + [1] * len(fake_s)
            n_total = len(img_paths)
            per_seed[seed][ds_name] = {}

            # Clean
            ds = RobustnessDataset(img_paths, lbls, transform=transform, pert_type=None, level=0)
            loader = DataLoader(ds, batch_size=config.test_batch_size, shuffle=False,
                                num_workers=config.num_workers, pin_memory=True)
            m = evaluate_on_loader(model, loader, device)
            per_seed[seed][ds_name]['Clean'] = m
            logger(f"      {ds_name:<10} Clean       n={n_total:<7} "
                   f"AUC={m['AUC']:.4f} EER={m['EER']:.2f}%")

            # 30 项扰动（同一批图）
            for pt in pert_types:
                for lv in levels:
                    ds = RobustnessDataset(img_paths, lbls, transform=transform,
                                           pert_type=pt, level=lv)
                    loader = DataLoader(ds, batch_size=config.test_batch_size, shuffle=False,
                                        num_workers=config.num_workers, pin_memory=True)
                    per_seed[seed][ds_name][f"{pt}_L{lv}"] = evaluate_on_loader(model, loader, device)

            avg_c = per_seed[seed][ds_name]['Clean']['AUC']
            avg_p = np.mean([per_seed[seed][ds_name][f"{t}_L{lv}"]['AUC']
                             for t in pert_types for lv in levels])
            logger(f"      {ds_name:<10} 30 项完成    clean_AUC={avg_c:.4f}  扰动平均_AUC={avg_p:.4f}")

    # 跨种子平均
    avg = {}
    for ds_cfg in config.eval_datasets:
        ds = ds_cfg['name']
        ss = [s for s in per_seed if ds in per_seed[s]]
        if not ss:
            continue
        avg[ds] = {}
        for label in per_seed[ss[0]][ds]:
            ms = [per_seed[s][ds][label] for s in ss]
            avg[ds][label] = {
                'AUC': float(np.mean([m['AUC'] for m in ms])),
                'AUC_std': float(np.std([m['AUC'] for m in ms])),
                'EER': float(np.mean([m['EER'] for m in ms])),
                'EER_std': float(np.std([m['EER'] for m in ms])),
                'AP':  float(np.mean([m['AP'] for m in ms])),
                'ACC': float(np.mean([m['ACC'] for m in ms])),
                'n_samples': ms[0]['n_samples'],
            }

    # 每数据集 × Clean + 6 扰动平均
    pert_avg = {}
    for ds, d in avg.items():
        pert_avg[ds] = {'Clean': d['Clean']}
        for t in pert_types:
            keys = [f"{t}_L{lv}" for lv in levels if f"{t}_L{lv}" in d]
            if keys:
                pert_avg[ds][t] = {
                    'AUC': float(np.mean([d[k]['AUC'] for k in keys])),
                    'EER': float(np.mean([d[k]['EER'] for k in keys])),
                    'AP':  float(np.mean([d[k]['AP']  for k in keys])),
                    'ACC': float(np.mean([d[k]['ACC'] for k in keys])),
                }

    overall_clean = {}
    if avg:
        overall_clean = {k: float(np.mean([d['Clean'][k] for d in avg.values()]))
                         for k in ['AUC', 'EER', 'AP', 'ACC']}

    overall_pert = {}
    for t in pert_types:
        arr = [pert_avg[ds][t] for ds in pert_avg if t in pert_avg[ds]]
        if arr:
            overall_pert[t] = {'AUC': float(np.mean([m['AUC'] for m in arr])),
                               'EER': float(np.mean([m['EER'] for m in arr]))}

    overall_all_31 = {}
    if avg:
        auc_all = []
        for ds in avg:
            auc_all.append(avg[ds]['Clean']['AUC'])
            for t in pert_types:
                for lv in levels:
                    k = f"{t}_L{lv}"
                    if k in avg[ds]:
                        auc_all.append(avg[ds][k]['AUC'])
        if auc_all:
            overall_all_31 = {'AUC': float(np.mean(auc_all))}

    return {
        'per_seed': per_seed, 'avg': avg, 'pert_avg': pert_avg,
        'overall_clean': overall_clean, 'overall_pert': overall_pert,
        'overall_all_31': overall_all_31,
        'seeds_used': seeds, 'levels_used': levels,
    }