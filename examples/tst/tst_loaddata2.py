#!/usr/bin/env python3
"""Simple VLA (Vision-Language-Action) Model Demo for Aloha Dataset (Fixed)"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import lightning.pytorch as pl
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# --------------------------
# 1. Configure Environment (Fix FFmpeg/torchcodec)
# --------------------------
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['LEROBOT_VIDEO_BACKEND'] = 'pyav'

# Monkey-patch to avoid torchcodec
import lerobot.datasets.lerobot_dataset as lrd

lrd.get_safe_default_codec = lambda: "pyav"


# --------------------------
# 2. Define Minimal VLA Model
# --------------------------
class SimpleVLAModel(pl.LightningModule):
    def __init__(self, img_shape=(3, 224, 224), lang_emb_dim=64, act_dim=14, lr=1e-4):
        super().__init__()
        self.save_hyperparameters()

        # --------------------------
        # Vision Branch (CNN for top camera images)
        # --------------------------
        self.vision_backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # (3,224,224) → (32,112,112)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # (32,112,112) → (64,56,56)
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),  # (64,56,56) → (128,28,28)
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),  # Global average pooling → (128,1,1)
            nn.Flatten(),  # Flatten to 128-dim vector
            nn.Linear(128, 128)  # Vision embedding (128-dim)
        )

        # --------------------------
        # Language Branch (Fixed instruction embedding)
        # --------------------------
        # Learnable embedding for "insert the peg into the hole" (Aloha task)
        self.lang_embedding = nn.Parameter(torch.randn(lang_emb_dim))  # Fixed instruction
        self.lang_proj = nn.Linear(lang_emb_dim, 128)  # Match vision embedding size

        # --------------------------
        # Fusion + Action Head
        # --------------------------
        self.fusion = nn.Linear(128 + 128, 256)  # Concat vision + language
        self.action_head = nn.Sequential(
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, act_dim)  # Predict 14-dim action
        )

    def forward(self, img):
        """VLA Forward Pass: img + fixed language → action"""
        # 1. Process vision (camera image)
        vision_emb = self.vision_backbone(img)  # (B, 128)

        # 2. Process language (fixed instruction)
        lang_emb = self.lang_embedding.unsqueeze(0).repeat(img.shape[0], 1)  # (B, 64)
        lang_emb = self.lang_proj(lang_emb)  # (B, 128)

        # 3. Fusion (concat vision + language)
        combined = torch.cat([vision_emb, lang_emb], dim=1)  # (B, 256)

        # 4. Predict action
        action = self.action_head(combined)  # (B, 14)
        return action

    def training_step(self, batch, batch_idx):
        """Train on image → action (with fixed language)"""
        # Preprocess image (normalize + resize to 224x224)
        img = batch['observation.images.top'].float() / 255.0  # (B, 3, H, W)
        img = F.interpolate(img, size=(224, 224), mode='bilinear', align_corners=False)

        # Ground-truth action
        gt_action = batch['action'].float()

        # Predict action with VLA model
        pred_action = self(img)

        # MSE loss (standard for BC/VLA)
        loss = F.mse_loss(pred_action, gt_action)
        self.log('train_loss', loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# --------------------------
# 3. Load Dataset + Train VLA Model
# --------------------------
def main():
    # Set seed for reproducibility
    pl.seed_everything(42, workers=True)

    # 1. Load OFFLINE Aloha dataset (valid parameters only!)
    print("=== Loading Offline Aloha Dataset (VLA Mode) ===")
    dataset = LeRobotDataset(
        repo_id="lerobot/aloha_sim_insertion_human",
        root=Path(
            "/home/zl/.cache/huggingface/hub/datasets--lerobot--aloha_sim_insertion_human/snapshots/0357a4bf2e61ae78827b17c7596528c8cf11a016"),
        episodes=None,
        image_transforms=None,
        delta_timestamps=None,
        tolerance_s=1e-4,
        revision=None,
        force_cache_sync=False,  # ✅ Valid (no download, use local cache)
        download_videos=False,  # ✅ Critical: no video download (offline)
        video_backend="pyav",  # ✅ Avoid torchcodec/FFmpeg
        batch_encoding_size=1,
    )
    print(f"✅ Dataset loaded! Frames: {dataset.num_frames}, Episodes: {dataset.num_episodes}")

    # 2. Create DataLoader (safe for CPU, no multiprocessing)
    dataloader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,  # Avoid video backend errors
        drop_last=True,
        pin_memory=False
    )

    # 3. Initialize VLA model
    vla_model = SimpleVLAModel(
        img_shape=(3, 224, 224),
        lang_emb_dim=64,
        act_dim=14,
        lr=1e-4
    )

    # 4. Train the model (5 epochs for fast demo)
    print("\n=== Starting VLA Model Training ===")
    trainer = pl.Trainer(
        max_epochs=5,
        accelerator="cpu",  # No GPU needed for demo
        logger=False,  # Disable logging (simpler)
        enable_checkpointing=False,  # No checkpoint saving
        log_every_n_steps=10
    )
    trainer.fit(vla_model, dataloader)

    # --------------------------
    # 4. Test Inference (VLA Prediction)
    # --------------------------
    print("\n=== VLA Model Inference Demo ===")
    vla_model.eval()
    with torch.no_grad():
        # Get a sample from the dataset
        sample = dataset[0]

        # Preprocess image (match training preprocessing)
        img = sample['observation.images.top'].float() / 255.0  # (3, H, W)
        img = F.interpolate(img.unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=False)

        # Predict action with VLA model
        pred_action = vla_model(img)

        # Print results
        print(f"Language Instruction: 'insert the peg into the hole'")
        print(f"Ground-Truth Action (first 5 dims): {sample['action'][:5]}")
        print(f"VLA Predicted Action (first 5 dims): {pred_action[0][:5].numpy()}")


if __name__ == "__main__":
    main()