#!/usr/bin/env python3

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import lightning.pytorch as pl
from pathlib import Path

from transformers import CLIPProcessor, CLIPModel

from lerobot.datasets.lerobot_dataset import LeRobotDataset


# --------------------------
# Environment (OFFLINE)
# --------------------------
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['LEROBOT_VIDEO_BACKEND'] = 'pyav'


# --------------------------
# Dataset Wrapper (UNCHANGED)
# --------------------------
class VLADataset(Dataset):

    def __init__(self, base_dataset: LeRobotDataset, seq_len=3):
        self.base = base_dataset
        self.seq_len = seq_len
        self.max_idx = len(base_dataset) - seq_len

    def __len__(self):
        return self.max_idx

    def __getitem__(self, idx):

        samples = [self.base[idx+i] for i in range(self.seq_len)]

        rgb1 = torch.stack([s["observation.images.cam1_rgb"] for s in samples])
        rgb2 = torch.stack([s["observation.images.cam2_rgb"] for s in samples])

        depth1 = torch.stack([s["observation.images.cam1_depth"] for s in samples])
        depth2 = torch.stack([s["observation.images.cam2_depth"] for s in samples])

        state = samples[-1]["observation.state"]
        action = samples[-1]["action"]

        instruction = samples[-1]["language_instruction"]

        return {
            "rgb1": rgb1,
            "rgb2": rgb2,
            "depth1": depth1,
            "depth2": depth2,
            "state": state,
            "action": action,
            "instruction": instruction
        }


# --------------------------
# Vision Encoder (CLIP ViT)
# --------------------------
class VisionEncoder(nn.Module):

    def __init__(self, model_path):
        super().__init__()

        self.clip_model = CLIPModel.from_pretrained(model_path)
        self.processor = CLIPProcessor.from_pretrained(model_path)

        for p in self.clip_model.parameters():
            p.requires_grad = False

        self.proj = nn.Linear(512, 256)

    def forward(self, x):
        """
        x: (B, T, C, H, W)
        """

        B, T, C, H, W = x.shape

        x = x.view(B*T, C, H, W)

        # convert to list of images for processor
        x = x.permute(0, 2, 3, 1).cpu().numpy()

        inputs = self.processor(
            images=list(x),
            return_tensors="pt"
        )

        pixel_values = inputs["pixel_values"].to(next(self.parameters()).device)

        with torch.no_grad():
            feat = self.clip_model.get_image_features(pixel_values)

        # normalize
        feat = feat / feat.norm(dim=-1, keepdim=True)

        feat = self.proj(feat)

        feat = feat.view(B, T, -1)

        feat = feat.mean(dim=1)

        return feat


# --------------------------
# VLA Model
# --------------------------
class VLAModel(pl.LightningModule):

    def __init__(self, act_dim=6, lr=1e-4):

        super().__init__()

        self.save_hyperparameters()

        # ===== LOCAL MODEL PATH =====
        # model_path = "/home/zl/models/clip-vit-base-patch32"
        model_path = "/home/zl/.cache/huggingface/hub/models--openai--clip-vit-base-patch32/snapshots/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"

        # vision encoders (shared CLIP)
        self.rgb_encoder = VisionEncoder(model_path)
        self.depth_encoder = VisionEncoder(model_path)

        # language encoder (LOCAL)
        self.clip_model = CLIPModel.from_pretrained(model_path)
        self.tokenizer = CLIPProcessor.from_pretrained(model_path)

        for p in self.clip_model.parameters():
            p.requires_grad = False

        self.lang_proj = nn.Linear(512, 256)

        # state encoder
        self.state_encoder = nn.Linear(7, 64)

        # transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)

        # action head
        self.head = nn.Sequential(
            nn.Linear(256 + 64, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, act_dim)
        )

    def encode_language(self, text_list):

        inputs = self.tokenizer(
            text=text_list,
            return_tensors="pt",
            padding=True
        ).to(self.device)

        with torch.no_grad():
            text_features = self.clip_model.get_text_features(**inputs)

        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        text_features = self.lang_proj(text_features)

        return text_features

    def forward(self, batch):

        rgb1 = batch["rgb1"]
        rgb2 = batch["rgb2"]
        depth1 = batch["depth1"]
        depth2 = batch["depth2"]

        state = batch["state"]
        instruction = batch["instruction"]

        # vision
        v1 = self.rgb_encoder(rgb1)
        v2 = self.rgb_encoder(rgb2)
        d1 = self.depth_encoder(depth1)
        d2 = self.depth_encoder(depth2)

        vision = (v1 + v2 + d1 + d2) / 4

        # language
        lang = self.encode_language(instruction)

        # fusion
        tokens = torch.stack([vision, lang], dim=1)

        fused = self.transformer(tokens)
        fused = fused.mean(dim=1)

        state_feat = self.state_encoder(state.float())

        fused = torch.cat([fused, state_feat], dim=1)

        action = self.head(fused)

        return action

    def training_step(self, batch, batch_idx):

        pred = self(batch)
        gt = batch["action"].float()

        loss = F.mse_loss(pred, gt)

        self.log("train_loss", loss, prog_bar=True)

        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# --------------------------
# Train
# --------------------------
def main():

    pl.seed_everything(42)

    dataset = LeRobotDataset(
        repo_id="nicacart/sim_harvest",
        root=Path("/home/zl/.cache/huggingface/lerobot/datasets/nicacart/sim_harvest"),
        video_backend="pyav",
    )

    print("frames:", dataset.num_frames)

    vla_dataset = VLADataset(dataset, seq_len=3)

    loader = DataLoader(
        vla_dataset,
        batch_size=4,   # reduced (CLIP is heavier)
        shuffle=True,
        num_workers=0
    )

    model = VLAModel()

    trainer = pl.Trainer(
        max_epochs=10,
        accelerator="auto",   # auto CPU/GPU
        logger=False,
        enable_checkpointing=False
    )

    trainer.fit(model, loader)


if __name__ == "__main__":
    main()