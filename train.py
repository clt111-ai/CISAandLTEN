# train.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import os
import numpy as np
from tqdm import tqdm
import json
import random
from pathlib import Path
from sklearn.metrics import roc_auc_score, accuracy_score

from config import Config
from model import Generator, Discriminator, compute_align_loss, compute_contrast_loss, load_pretrained_weights_for_gan


def collect_images_from_dirs(directories, sample_ratio=1.0, recursive=True):
    all_images = []
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}

    for directory in directories:
        if not os.path.exists(directory):
            print(f"Warning: Directory {directory} does not exist, skipping...")
            continue

        if recursive:
            image_files = list(Path(directory).rglob("*"))
        else:
            image_files = list(Path(directory).iterdir())

        valid_images = [
            str(f) for f in image_files
            if f.is_file() and f.suffix.lower() in image_extensions
        ]
        all_images.extend(valid_images)
        print(f"Found {len(valid_images)} images in {directory}")

    if sample_ratio < 1.0:
        sample_size = max(1, int(len(all_images) * sample_ratio))
        all_images = random.sample(all_images, sample_size)
        print(f"Sampled {len(all_images)} images (ratio: {sample_ratio})")

    return all_images


class PairedDataset(Dataset):
    def __init__(self, real_dirs, fake_dirs, transform=None, sample_ratio=1.0, recursive=True):
        self.transform = transform
        self.real_images = collect_images_from_dirs(real_dirs, sample_ratio, recursive)
        self.fake_images = collect_images_from_dirs(fake_dirs, sample_ratio, recursive)
        max_len = max(len(self.real_images), len(self.fake_images))
        if max_len == 0:
            raise ValueError("No images found in the specified directories!")
        if len(self.real_images) < max_len:
            self.real_images = self.real_images * (max_len // len(self.real_images) + 1)
            self.real_images = self.real_images[:max_len]
        if len(self.fake_images) < max_len:
            self.fake_images = self.fake_images * (max_len // len(self.fake_images) + 1)
            self.fake_images = self.fake_images[:max_len]
        self.length = max_len
        print(f"Dataset size: {self.length} pairs")

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        real_path = self.real_images[idx]
        fake_path = self.fake_images[idx]
        try:
            real_img = Image.open(real_path).convert('RGB')
            fake_img = Image.open(fake_path).convert('RGB')
            if self.transform:
                real_img = self.transform(real_img)
                fake_img = self.transform(fake_img)
            return real_img, fake_img
        except Exception as e:
            print(f"Error loading image: {e}")
            dummy = torch.zeros(3, 256, 256) if self.transform else Image.new('RGB', (256, 256), color='black')
            return dummy, dummy


class Trainer:
    def __init__(self, config):
        self.config = config
        self.device = config.device

        self.G = Generator(config).to(self.device)
        self.D = Discriminator(config).to(self.device)

        load_pretrained_weights_for_gan(self.G, self.D, config.pretrained_weights_path, self.device)

        opt_G_params = [p for p in self.G.parameters() if p.requires_grad]
        opt_D_params = [p for p in self.D.parameters() if p.requires_grad]
        self.opt_G = optim.Adam(opt_G_params, lr=config.lr_G, weight_decay=config.weight_decay)
        self.opt_D = optim.Adam(opt_D_params, lr=config.lr_D, weight_decay=config.weight_decay)

        self.train_loader, self.test_loader = self._get_data_loaders()

        self.best_auc = 0.0
        self.history = {'train_loss_D': [], 'train_loss_G': [], 'test_auc': []}

    def _get_data_loaders(self):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        train_dataset = PairedDataset(
            real_dirs=self.config.train_real_dirs,
            fake_dirs=self.config.train_fake_dirs,
            transform=transform,
            sample_ratio=self.config.train_sample_ratio,
            recursive=self.config.recursive_search
        )

        test_dataset_real = collect_images_from_dirs(self.config.test_real_dirs, self.config.test_sample_ratio, self.config.recursive_search)
        test_dataset_fake = collect_images_from_dirs(self.config.test_fake_dirs, self.config.test_sample_ratio, self.config.recursive_search)

        class TestDataset(Dataset):
            def __init__(self, real_imgs, fake_imgs, transform):
                self.images = real_imgs + fake_imgs
                self.labels = [0]*len(real_imgs) + [1]*len(fake_imgs)
                self.transform = transform
            def __len__(self):
                return len(self.images)
            def __getitem__(self, idx):
                img = Image.open(self.images[idx]).convert('RGB')
                if self.transform:
                    img = self.transform(img)
                return img, self.labels[idx]

        test_dataset = TestDataset(test_dataset_real, test_dataset_fake, transform)

        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True,
                                  num_workers=self.config.num_workers, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=self.config.batch_size, shuffle=False,
                                 num_workers=self.config.num_workers, pin_memory=True)
        return train_loader, test_loader

    def set_requires_grad(self, model, requires_grad):
        for p in model.parameters():
            p.requires_grad = requires_grad

    def train_epoch(self, epoch):
        self.G.train()
        self.D.train()
        total_loss_D = 0.0
        total_loss_G = 0.0
        total_acc_img = 0.0
        total_acc_feat = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}")
        for real_imgs, fake_imgs in pbar:
            real_imgs = real_imgs.to(self.device)
            fake_imgs = fake_imgs.to(self.device)
            batch_size = real_imgs.size(0)
            all_imgs = torch.cat([real_imgs, fake_imgs], dim=0)

            # --------------------- 训练 D ---------------------
            self.set_requires_grad(self.G, False)
            self.set_requires_grad(self.D, True)

            d_cls_r, logit_r = self.D.forward_image(real_imgs, return_cls=True)
            loss_ce_r = F.cross_entropy(logit_r, torch.zeros(batch_size, device=self.device).long())

            d_cls_f, logit_f = self.D.forward_image(fake_imgs, return_cls=True)
            loss_ce_f = F.cross_entropy(logit_f, torch.ones(batch_size, device=self.device).long())

            with torch.no_grad():
                g_clip_tokens, g_adp_tokens = self.G(all_imgs)
            logit_ft = self.D.forward_features(g_clip_tokens, g_adp_tokens)
            loss_ce_ft = F.cross_entropy(logit_ft, torch.ones(2*batch_size, device=self.device).long())

            # 收集指定层的 class token 用于损失计算
            align_layers = self.config.align_layers
            contrast_layers = self.config.contrast_layers

            real_cls_list = []
            fake_cls_list = []
            for layer_idx in align_layers:
                if layer_idx < len(g_clip_tokens):
                    real_cls_list.append(g_clip_tokens[layer_idx][:batch_size, 0, :])
                    fake_cls_list.append(g_clip_tokens[layer_idx][batch_size:, 0, :])
            align_loss = compute_align_loss(real_cls_list, fake_cls_list)

            real_cls_contrast = []
            fake_cls_contrast = []
            for layer_idx in contrast_layers:
                if layer_idx < len(g_clip_tokens):
                    real_cls_contrast.append(g_clip_tokens[layer_idx][:batch_size, 0, :])
                    fake_cls_contrast.append(g_clip_tokens[layer_idx][batch_size:, 0, :])
            cl_loss = compute_contrast_loss(real_cls_contrast, fake_cls_contrast, temperature=self.config.temperature)

            loss_D = (self.config.lambda_ce * (loss_ce_r + loss_ce_f + loss_ce_ft) +
                      self.config.lambda_align * align_loss +
                      self.config.lambda_cl * cl_loss)

            self.opt_D.zero_grad()
            loss_D.backward()
            self.opt_D.step()

            # --------------------- 训练 G ---------------------
            self.set_requires_grad(self.G, True)
            self.set_requires_grad(self.D, False)

            g_clip_tokens, g_adp_tokens = self.G(all_imgs)
            logit_g = self.D.forward_features(g_clip_tokens, g_adp_tokens)
            probs = F.softmax(logit_g, dim=1)
            real_prob = probs[:, 0]
            loss_G = -torch.mean(torch.log(real_prob + 1e-8))

            self.opt_G.zero_grad()
            loss_G.backward()
            self.opt_G.step()

            # --------------------- 统计 ACC ---------------------
            with torch.no_grad():
                pred_r = logit_r.argmax(dim=1)
                pred_f = logit_f.argmax(dim=1)
                acc_img = (pred_r.eq(0).sum().item() + pred_f.eq(1).sum().item()) / (2 * batch_size)
                pred_ft = logit_ft.argmax(dim=1)
                acc_feat = pred_ft.eq(1).sum().item() / (2 * batch_size)

            total_loss_D += loss_D.item()
            total_loss_G += loss_G.item()
            total_acc_img += acc_img
            total_acc_feat += acc_feat
            num_batches += 1

            pbar.set_postfix({
                'CE_R': f'{loss_ce_r.item():.3f}',
                'CE_F': f'{loss_ce_f.item():.3f}',
                'CE_Ft': f'{loss_ce_ft.item():.3f}',
                'Align': f'{align_loss.item():.3f}',
                'CL': f'{cl_loss.item():.3f}',
                'L_D': f'{loss_D.item():.3f}',
                'L_G': f'{loss_G.item():.3f}',
                'ACC_IMG': f'{acc_img*100:.1f}%',
                'ACC_FT': f'{acc_feat*100:.1f}%'
            })

        avg_loss_D = total_loss_D / num_batches
        avg_loss_G = total_loss_G / num_batches
        avg_acc_img = total_acc_img / num_batches
        avg_acc_feat = total_acc_feat / num_batches
        return avg_loss_D, avg_loss_G, avg_acc_img, avg_acc_feat

    def test(self):
        self.D.eval()
        all_labels = []
        all_probs = []
        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc="Testing"):
                images = images.to(self.device)
                logits = self.D.forward_image(images)
                probs = F.softmax(logits, dim=1)
                all_labels.extend(labels.numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())
        acc = accuracy_score(all_labels, (np.array(all_probs) > 0.5).astype(int))
        auc = roc_auc_score(all_labels, all_probs)
        return acc, auc

    def save_checkpoint(self, epoch, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'G_state_dict': self.G.state_dict(),
            'D_state_dict': self.D.state_dict(),
            'opt_G': self.opt_G.state_dict(),
            'opt_D': self.opt_D.state_dict(),
            'best_auc': self.best_auc,
            'config': self.config.__dict__
        }
        if is_best:
            torch.save(checkpoint, os.path.join(self.config.save_dir, 'best_model.pth'))
            print(f"Saved best model with Test AUC {self.best_auc:.4f}")
        else:
            torch.save(checkpoint, os.path.join(self.config.save_dir, f'checkpoint_epoch_{epoch}.pth'))

    def train(self):
        for epoch in range(self.config.epochs):
            loss_D, loss_G, acc_img, acc_feat = self.train_epoch(epoch)
            test_acc, test_auc = self.test()
            self.history['train_loss_D'].append(loss_D)
            self.history['train_loss_G'].append(loss_G)
            self.history['test_auc'].append(test_auc)
            print(f"Epoch {epoch+1}: Loss D={loss_D:.4f}, Loss G={loss_G:.4f}, "
                  f"ACC_IMG={acc_img*100:.2f}%, ACC_FT={acc_feat*100:.2f}%, "
                  f"Test Acc={test_acc*100:.2f}%, Test AUC={test_auc:.4f}")

            is_best = test_auc > self.best_auc
            if is_best:
                self.best_auc = test_auc
            self.save_checkpoint(epoch, is_best)

            with open(os.path.join(self.config.save_dir, 'history.json'), 'w') as f:
                json.dump(self.history, f, indent=2)


def main():
    config = Config()
    trainer = Trainer(config)
    trainer.train()


if __name__ == "__main__":
    main()