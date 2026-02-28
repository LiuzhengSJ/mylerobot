#!/usr/bin/env python3
"""VLA Model with 3 Consecutive Images (Sequence Input) — Laptop-Friendly"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import lightning.pytorch as pl
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# --------------------------
# 1. Configure Environment (Fix FFmpeg/torchcodec — Same as Before)
# --------------------------
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['LEROBOT_VIDEO_BACKEND'] = 'pyav'

# Monkey-patch to avoid torchcodec
import lerobot.datasets.lerobot_dataset as lrd
lrd.get_safe_default_codec = lambda: "pyav"

# --------------------------
# 2. Custom Dataset Wrapper for 3-Image Sequences
# --------------------------
# Wrap LeRobotDataset to return 3 consecutive images (t, t+1, t+2) + action
class SequenceVLADataset(Dataset):
    def __init__(self, base_dataset: LeRobotDataset, seq_length: int = 3):
        self.base_dataset = base_dataset
        self.seq_length = seq_length  # Fixed to 3 for laptop training
        self.max_idx = len(base_dataset) - seq_length  # Avoid out-of-bounds

    def __len__(self):
        return self.max_idx

    def __getitem__(self, idx):
        """Return 3 consecutive images (t, t+1, t+2) + the final action (t+2)"""
        # Collect 3 consecutive samples
        seq_samples = []
        for i in range(self.seq_length):
            seq_samples.append(self.base_dataset[idx + i])

        # 1. Stack 3 images (sequence dimension first: (3, 3, H, W))
        # Each image is (3, H, W) → stack to (seq_len, 3, H, W)
        img_seq = torch.stack([s['observation.images.top'] for s in seq_samples], dim=0)

        # 2. Get the final action (corresponds to the 3rd image — t+2)
        final_action = seq_samples[-1]['action']

        # 3. Return sequence data as dict
        return {
            'img_seq': img_seq,  # (3, 3, H, W) — (seq_len, channels, height, width)
            'action': final_action  # (14) — robot action for the 3rd frame
        }

# --------------------------
# 3. VLA Model with 3-Image Sequence Input
# --------------------------
class SequenceVLAModel(pl.LightningModule):
    def __init__(self, seq_length=3, img_shape=(3, 224, 224), lang_emb_dim=64, act_dim=14, lr=1e-4):
        super().__init__()
        self.save_hyperparameters()

        # --------------------------
        # Vision Branch (3-Image Sequence → Embedding)
        # Use Conv3d to process spatial (H/W) + temporal (seq_len) information
        # Input: (B, 3, 3, 224, 224) → (batch, channels, seq_len, height, width)
        self.vision_backbone = nn.Sequential(
            # Conv3d: (B, 3, 3, 224, 224) → (B, 32, 3, 112, 112)
            nn.Conv3d(in_channels=3, out_channels=32, kernel_size=(3, 3, 3),
                      stride=(1, 2, 2), padding=(1, 1, 1)),
            nn.ReLU(),
            # Conv3d: (B, 32, 3, 112, 112) → (B, 64, 3, 56, 56)
            nn.Conv3d(in_channels=32, out_channels=64, kernel_size=(3, 3, 3),
                      stride=(1, 2, 2), padding=(1, 1, 1)),
            nn.ReLU(),
            # Conv3d: (B, 64, 3, 56, 56) → (B, 128, 1, 28, 28) (reduce temporal dim to 1)
            nn.Conv3d(in_channels=64, out_channels=128, kernel_size=(3, 3, 3),
                      stride=(3, 2, 2), padding=(0, 1, 1)),
            nn.ReLU(),
            # Global Average Pooling: (B, 128, 1, 28, 28) → (B, 128, 1, 1, 1)
            nn.AdaptiveAvgPool3d((1, 1, 1)),
            # Flatten: (B, 128, 1, 1, 1) → (B, 128)
            nn.Flatten(),
            # Project to fixed vision embedding
            nn.Linear(128, 128)
        )

        # --------------------------
        # Language Branch (Fixed Instruction — Same as Before)
        # --------------------------
        self.lang_embedding = nn.Parameter(torch.randn(lang_emb_dim))  # Learnable task embedding
        self.lang_proj = nn.Linear(lang_emb_dim, 128)  # Match vision embedding size

        # --------------------------
        # Fusion + Action Head (Same as Before)
        # --------------------------
        self.fusion = nn.Linear(128 + 128, 256)  # Concat vision + language
        self.action_head = nn.Sequential(
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, act_dim)  # Predict 14-dim action
        )

    def forward(self, img_seq):
        """VLA Forward Pass: 3-image sequence + fixed language → action"""
        # 1. Preprocess image sequence (resize each frame to 224x224)
        # img_seq shape: (B, 3, 3, H, W) → (B, seq_len, channels, H, W)
        B, seq_len, C, H, W = img_seq.shape
        # Reshape to (B×seq_len, C, H, W) for batch interpolation
        img_flat = img_seq.view(-1, C, H, W)  # (B*3, 3, H, W)
        img_resized = F.interpolate(img_flat, size=(224, 224),
                                    mode='bilinear', align_corners=False)  # (B*3, 3, 224, 224)
        # Reshape back to (B, C, seq_len, 224, 224) (Conv3d expects channels first)
        img_seq_resized = img_resized.view(B, seq_len, C, 224, 224).permute(0, 2, 1, 3, 4)  # (B, 3, 3, 224, 224)
        # Normalize to [0, 1]
        img_seq_normalized = img_seq_resized.float() / 255.0

        # 2. Process vision sequence (3 images → embedding)
        vision_emb = self.vision_backbone(img_seq_normalized)  # (B, 128)

        # 3. Process language (fixed instruction)
        lang_emb = self.lang_embedding.unsqueeze(0).repeat(B, 1)  # (B, 64)
        lang_emb = self.lang_proj(lang_emb)  # (B, 128)

        # 4. Fusion + Action Prediction
        combined = torch.cat([vision_emb, lang_emb], dim=1)  # (B, 256)
        action = self.action_head(combined)  # (B, 14)

        return action

    def training_step(self, batch, batch_idx):
        """Train on 3-image sequence → action"""
        # Get batch data
        img_seq = batch['img_seq']  # (B, 3, 3, H, W) — (batch, seq_len, channels, H, W)
        gt_action = batch['action'].float()  # (B, 14)

        # Predict action with VLA model
        pred_action = self(img_seq)

        # MSE loss (standard for BC/VLA)
        loss = F.mse_loss(pred_action, gt_action)
        self.log('train_loss', loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)

# --------------------------
# 4. Load Dataset + Train Sequence VLA Model
# --------------------------
def main():
    # Set seed for reproducibility
    pl.seed_everything(42, workers=True)

    # 1. Load Base LeRobot Dataset (Offline — Same as Before)
    print("=== Loading Base Aloha Dataset ===")
    base_dataset = LeRobotDataset(
        repo_id="lerobot/aloha_sim_insertion_human",
        root=Path("/home/zl/.cache/huggingface/hub/datasets--lerobot--aloha_sim_insertion_human/snapshots/0357a4bf2e61ae78827b17c7596528c8cf11a016"),
        episodes=None,
        image_transforms=None,
        delta_timestamps=None,
        tolerance_s=1e-4,
        revision=None,
        force_cache_sync=False,
        download_videos=False,
        video_backend="pyav",
        batch_encoding_size=1,
    )
    print(f"✅ Base dataset loaded! Frames: {base_dataset.num_frames}")

    # 2. Wrap Base Dataset for 3-Image Sequences
    seq_length = 3
    seq_dataset = SequenceVLADataset(base_dataset, seq_length=seq_length)
    print(f"✅ Sequence dataset created! Sequence length: {seq_length}, Valid samples: {len(seq_dataset)}")

    # 3. Create DataLoader (Laptop-Friendly: batch_size=16, num_workers=0)
    dataloader = DataLoader(
        seq_dataset,
        batch_size=16,  # Small batch size for laptop CPU memory
        shuffle=True,
        num_workers=0,  # Avoid multiprocessing memory issues
        drop_last=True,
        pin_memory=False
    )

    # 4. Initialize Sequence VLA Model
    vla_model = SequenceVLAModel(
        seq_length=seq_length,
        img_shape=(3, 224, 224),
        lang_emb_dim=64,
        act_dim=14,
        lr=1e-4
    )

    # 5. Train the Model (Laptop-Friendly: 5 epochs, CPU, no checkpointing)
    print("\n=== Starting Sequence VLA Model Training ===")
    trainer = pl.Trainer(
        max_epochs=5,
        accelerator="cpu",  # Optimized for laptop CPU
        logger=False,
        enable_checkpointing=False,
        log_every_n_steps=10
    )
    trainer.fit(vla_model, dataloader)

    # --------------------------
    # 6. Test Inference (3-Image Sequence)
    # --------------------------
    print("\n=== Sequence VLA Model Inference Demo ===")
    vla_model.eval()
    with torch.no_grad():
        # Get a sample sequence from the dataset
        sample_seq = seq_dataset[0]
        img_seq = sample_seq['img_seq'].unsqueeze(0)  # (1, 3, 3, H, W) — add batch dim

        # Predict action with VLA model
        pred_action = vla_model(img_seq)

        # Print results
        print(f"Language Instruction: 'insert the peg into the hole'")
        print(f"Ground-Truth Action (first 5 dims): {sample_seq['action'][:5]}")
        print(f"Sequence VLA Predicted Action (first 5 dims): {pred_action[0][:5].numpy()}")

    import time
    print(f'time = {time.time()}')

if __name__ == "__main__":
    main()