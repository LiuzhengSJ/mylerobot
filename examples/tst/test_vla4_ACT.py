#!/usr/bin/env python3

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import lightning.pytorch as pl
from pathlib import Path
from transformers import CLIPTokenizer, CLIPTextModel, CLIPModel

from lerobot.datasets.lerobot_dataset import LeRobotDataset

# --------------------------
# ENV
# --------------------------
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['LEROBOT_VIDEO_BACKEND'] = 'pyav'


# --------------------------
# Dataset (ACT style)
# --------------------------
class ACTDataset(Dataset):

    def __init__(self, base_dataset, obs_len=3, pred_len=5):
        self.base = base_dataset
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.max_idx = len(base_dataset) - obs_len - pred_len

    def __len__(self):
        return self.max_idx

    def __getitem__(self, idx):

        obs_samples = [self.base[idx+i] for i in range(self.obs_len)]
        act_samples = [self.base[idx+self.obs_len+i] for i in range(self.pred_len)]

        rgb1 = torch.stack([s["observation.images.cam1_rgb"] for s in obs_samples])
        rgb2 = torch.stack([s["observation.images.cam2_rgb"] for s in obs_samples])
        depth1 = torch.stack([s["observation.images.cam1_depth"] for s in obs_samples])
        depth2 = torch.stack([s["observation.images.cam2_depth"] for s in obs_samples])

        state = obs_samples[-1]["observation.state"]

        actions = torch.stack([s["action"] for s in act_samples])

        instruction = obs_samples[-1]["language_instruction"]

        return {
            "rgb1": rgb1,
            "rgb2": rgb2,
            "depth1": depth1,
            "depth2": depth2,
            "state": state,
            "actions": actions,
            "instruction": instruction
        }


# --------------------------
# Vision Encoder (CLIP ViT)
# --------------------------
class VisionEncoder(nn.Module):

    def __init__(self, model_path):
        super().__init__()
        self.clip = CLIPModel.from_pretrained(model_path)
        # self.clip.eval()

        for p in self.clip.parameters():
            p.requires_grad = False

        self.proj = nn.Linear(768, 256)

    def forward(self, x):

        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        x = F.interpolate(x, size=(224, 224))
        x = x.float() / 255.0

        # x = F.interpolate(x, size=(224,224))

        # feat = self.clip.get_image_features(pixel_values=x)
        outputs = self.clip.vision_model(pixel_values=x)

        # feat = outputs.last_hidden_state[:, 0]
        feat = outputs.pooler_output
        feat = self.proj(feat)

        feat = feat.view(B, T, -1)
        # feat = feat.mean(dim=1)

        return feat  # KEEP temporal dimension


# --------------------------
# ACT Model
# --------------------------
class ACTModel(pl.LightningModule):

    def __init__(self,
                 model_path,
                 act_dim=6,
                 pred_len=5,
                 lr=1e-4):

        super().__init__()
        self.save_hyperparameters()

        self.pred_len = pred_len

        # vision
        self.rgb_encoder = VisionEncoder(model_path)
        self.depth_encoder = VisionEncoder(model_path)

        # language
        self.tokenizer = CLIPTokenizer.from_pretrained(model_path)
        self.text_encoder = CLIPTextModel.from_pretrained(model_path)

        for p in self.text_encoder.parameters():
            p.requires_grad = False

        self.lang_proj = nn.Linear(512, 256)

        # state
        self.state_encoder = nn.Linear(7, 256)

        # temporal transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)

        # action chunk head
        self.head = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, pred_len * act_dim)
        )

    def encode_language(self, text_list):

        tokens = self.tokenizer(
            text_list,
            padding=True,
            return_tensors="pt"
        ).to(self.device)

        outputs = self.text_encoder(**tokens)
        emb = outputs.last_hidden_state[:,0]

        return self.lang_proj(emb)

    def forward(self, batch):
        rgb1 = batch["rgb1"]
        rgb2 = batch["rgb2"]
        depth1 = batch["depth1"]
        depth2 = batch["depth2"]
        state = batch["state"]

        # -------- Vision --------
        v1 = self.rgb_encoder(rgb1)
        v2 = self.rgb_encoder(rgb2)
        d1 = self.depth_encoder(depth1)
        d2 = self.depth_encoder(depth2)

        vision = (v1 + v2 + d1 + d2) / 4  # (B, T, 256)

        # -------- Language --------
        lang = self.encode_language(batch["instruction"])  # (B, 256)
        lang = lang.unsqueeze(1).repeat(1, vision.shape[1], 1)  # (B, T, 256)

        # -------- State --------
        state_feat = self.state_encoder(state.float())  # (B, 256)
        state_feat = state_feat.unsqueeze(1).repeat(1, vision.shape[1], 1)  # (B, T, 256)

        # -------- Fusion --------
        # tokens = vision + lang + state_feat  # ✅ (B, T, 256)

        self.fusion = nn.Linear(256 * 3, 256)

        tokens = torch.cat([vision, lang, state_feat], dim=-1)
        tokens = self.fusion(tokens)



        # -------- Temporal Transformer --------
        fused = self.transformer(tokens)  # (B, T, 256)

        # ACT uses last timestep
        fused = fused[:, -1]  # (B, 256)

        # -------- Action Chunk Prediction --------
        out = self.head(fused)  # (B, pred_len * act_dim)

        B = out.shape[0]
        out = out.view(B, self.pred_len, -1)

        return out

    def training_step(self, batch, batch_idx):

        pred = self(batch)
        gt = batch["actions"].float()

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

    # model_path = "/home/zl/models/clip-vit-base-patch32"
    model_path = "/home/zl/.cache/huggingface/hub/models--openai--clip-vit-base-patch32/snapshots/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"

    dataset = LeRobotDataset(
        repo_id="nicacart/sim_harvest",
        root=Path.home()/".cache/huggingface/lerobot/datasets/nicacart/sim_harvest",
        video_backend="pyav",
    )

    print("frames:", dataset.num_frames)

    act_dataset = ACTDataset(dataset, obs_len=3, pred_len=5)

    loader = DataLoader(
        act_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0
    )

    model = ACTModel(
        model_path=model_path,
        pred_len=5
    )

    trainer = pl.Trainer(
        max_epochs=10,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False
    )

    trainer.fit(model, loader)


if __name__ == "__main__":
    main()