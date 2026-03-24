#!/usr/bin/env python3
"""
VLA Training for Custom LeRobot Dataset
Supports:
- cam1_rgb
- cam2_rgb
- cam1_depth
- cam2_depth
- language_instruction
- action (6D)


with clash running,
use
'
    export http_proxy=http://127.0.0.1:7890
    export https_proxy=http://127.0.0.1:7890
'
before ros2 run xx.py

"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import lightning.pytorch as pl
from pathlib import Path
import torchvision.models as models
from transformers import CLIPTokenizer, CLIPTextModel

from lerobot.datasets.lerobot_dataset import LeRobotDataset

# --------------------------
# Environment Fix
# --------------------------
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'  # Add this too
os.environ['LEROBOT_VIDEO_BACKEND'] = 'pyav'


# --------------------------
# Dataset Wrapper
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
# Vision Encoder
# --------------------------
class VisionEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        backbone = models.resnet18(weights=None)

        backbone.fc = nn.Identity()

        self.backbone = backbone

        self.proj = nn.Linear(512, 256)

    def forward(self, x):

        B, T, C, H, W = x.shape

        x = x.view(B*T, C, H, W)

        x = F.interpolate(x, size=(224,224))

        x = x.float() / 255.0

        feat = self.backbone(x)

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

        # vision encoders
        self.rgb_encoder = VisionEncoder()
        self.depth_encoder = VisionEncoder()

        # language encoder
        self.tokenizer = CLIPTokenizer.from_pretrained(
            "/home/zl/.cache/huggingface/hub/models--openai--clip-vit-base-patch32/snapshots/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
        )
        # self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        self.text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32")

        for p in self.text_encoder.parameters():
            p.requires_grad = False

        self.lang_proj = nn.Linear(512,256)

        # state encoder
        self.state_encoder = nn.Linear(7,64)

        # fusion transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)

        # action head
        self.head = nn.Sequential(
            nn.Linear(256+64,256),
            nn.ReLU(),
            nn.Linear(256,128),
            nn.ReLU(),
            nn.Linear(128,act_dim)
        )

    def encode_language(self, text_list):

        tokens = self.tokenizer(
            text_list,
            padding=True,
            return_tensors="pt"
        ).to(self.device)

        outputs = self.text_encoder(**tokens)

        emb = outputs.last_hidden_state[:,0]

        emb = self.lang_proj(emb)

        return emb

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

        vision = (v1+v2+d1+d2)/4

        # language
        lang = self.encode_language(instruction)

        # fusion tokens
        tokens = torch.stack([vision,lang],dim=1)

        fused = self.transformer(tokens)

        fused = fused.mean(dim=1)

        state_feat = self.state_encoder(state.float())

        fused = torch.cat([fused,state_feat],dim=1)

        action = self.head(fused)

        return action

    def training_step(self,batch,batch_idx):

        pred = self(batch)

        gt = batch["action"].float()

        loss = F.mse_loss(pred,gt)

        self.log("train_loss",loss,prog_bar=True)

        return loss

    def configure_optimizers(self):

        return torch.optim.Adam(self.parameters(),lr=self.hparams.lr)


# --------------------------
# Train
# --------------------------
def main():

    pl.seed_everything(42)

    dataset = LeRobotDataset(
        repo_id="nicacart/sim_harvest",
        root=Path.home()/".cache/huggingface/lerobot/datasets/nicacart/sim_harvest",
        video_backend="pyav",
    )

    print("frames:",dataset.num_frames)

    vla_dataset = VLADataset(dataset,seq_len=3)

    loader = DataLoader(
        vla_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0
    )

    model = VLAModel()

    trainer = pl.Trainer(
        max_epochs=10,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False
    )

    trainer.fit(model,loader)


if __name__=="__main__":
    main()