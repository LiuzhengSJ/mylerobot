#!/usr/bin/env python3
"""Train BC model with offline aloha_sim_insertion_human dataset (No Video/FFmpeg Fix)"""
import os
import torch
from pathlib import Path
from torch.utils.data import DataLoader
import lightning.pytorch as pl

# 1. Set strict offline mode + disable torchcodec/video loading
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['LEROBOT_VIDEO_BACKEND'] = 'pyav'  # Force pyav (avoids torchcodec/FFmpeg)

# 2. Import with error handling for video backends
try:
    import lerobot
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
except ImportError as e:
    print("ERROR: lerobot is not installed correctly!")
    print("Fix: Run in your lerobot environment:")
    print("python -m pip install git+https://github.com/lerobot/lerobot.git")
    raise e


# 3. Simple Behavior Cloning Model (only uses state/action - no video)
class SimpleBCModel(pl.LightningModule):
    def __init__(self, obs_dim, act_dim, hidden_dims=[256, 256], lr=1e-4):
        super().__init__()
        self.save_hyperparameters()

        # MLP network for state -> action regression
        layers = []
        input_dim = obs_dim
        for h_dim in hidden_dims:
            layers.append(torch.nn.Linear(input_dim, h_dim))
            layers.append(torch.nn.ReLU())
            input_dim = h_dim
        layers.append(torch.nn.Linear(input_dim, act_dim))
        self.model = torch.nn.Sequential(*layers)

        self.loss_fn = torch.nn.MSELoss()

    def forward(self, obs):
        """Predict action from observation (no video needed)"""
        return self.model(obs)

    def training_step(self, batch, batch_idx):
        """Only use state/action (ignore video)"""
        obs = batch['observation.state'].float()
        actions = batch['action'].float()

        pred_actions = self(obs)
        loss = self.loss_fn(pred_actions, actions)

        self.log('train_loss', loss, prog_bar=True, logger=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# 4. Configuration (disable video loading)
CONFIG = {
    "seed": 42,
    "batch_size": 64,
    "num_epochs": 10,
    "learning_rate": 1e-4,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "repo_id": "lerobot/aloha_sim_insertion_human",
    "root": "/home/zl/.cache/huggingface/hub/datasets--lerobot--aloha_sim_insertion_human/snapshots/0357a4bf2e61ae78827b17c7596528c8cf11a016",
    "output_dir": "./bc_aloha_train_results"
}

# 5. Set random seed
pl.seed_everything(CONFIG["seed"], workers=True)


def main():
    # 6. Critical: Monkey-patch video backend to avoid torchcodec
    # Force pyav (no FFmpeg/torchcodec required)
    import lerobot.datasets.lerobot_dataset as lrd
    lrd.get_safe_default_codec = lambda: "pyav"  # Override torchcodec default

    # 7. Load dataset with NO video download/loading
    print(f"=== Loading Offline Dataset (No Video) ===")
    print(f"Repo ID: {CONFIG['repo_id']}")
    print(f"Local root path: {CONFIG['root']}")

    dataset = LeRobotDataset(
        repo_id=CONFIG["repo_id"],
        root=Path(CONFIG["root"]),
        episodes=None,
        image_transforms=None,
        delta_timestamps=None,
        tolerance_s=1e-4,
        revision=None,
        force_cache_sync=False,
        download_videos=False,  # Critical: disable video download
        video_backend="pyav",  # Use pyav instead of torchcodec
        batch_encoding_size=1,
    )

    # Verify dataset load (only check state/action)
    print(f"✅ Dataset loaded successfully!")
    print(f"Total frames: {dataset.num_frames}")
    print(f"Total episodes: {dataset.num_episodes}")

    # Test sample (ignore video keys)
    sample = dataset[0]
    obs_shape = sample['observation.state'].shape
    act_shape = sample['action'].shape
    print(f"Observation state shape: {obs_shape}")
    print(f"Action shape: {act_shape}")

    # 8. Create DataLoader (num_workers=0 to avoid multiprocessing video errors)
    print(f"\n=== Creating DataLoader ===")
    train_loader = DataLoader(
        dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=0,  # Critical: 0 workers to avoid video backend issues
        pin_memory=True if CONFIG["device"] == "cuda" else False,
        drop_last=True
    )

    # 9. Initialize model and train
    print(f"\n=== Initializing BC Model ===")
    obs_dim = obs_shape[0]
    act_dim = act_shape[0]

    model = SimpleBCModel(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dims=[256, 256],
        lr=CONFIG["learning_rate"]
    )
    print(f"✅ Model initialized (obs_dim={obs_dim}, act_dim={act_dim})")

    # 10. Setup Trainer (no video-related processing)
    print(f"\n=== Starting Training ===")
    trainer = pl.Trainer(
        max_epochs=CONFIG["num_epochs"],
        accelerator=CONFIG["device"],
        devices=1,
        default_root_dir=CONFIG["output_dir"],
        logger=True,
        enable_checkpointing=True,
        log_every_n_steps=10,
    )

    # 11. Run training (only uses state/action - no video)
    trainer.fit(model, train_loader)

    # 12. Save model
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    final_model_path = os.path.join(CONFIG["output_dir"], "final_bc_model.pt")
    torch.save(model.state_dict(), final_model_path)
    print(f"\n✅ Training completed!")
    print(f"Model saved to: {final_model_path}")

    # 13. Test inference
    print(f"\n=== Testing Inference ===")
    model.eval()
    with torch.no_grad():
        sample_obs = torch.tensor(dataset[0]['observation.state'], dtype=torch.float32).unsqueeze(0)
        pred_action = model(sample_obs)

        print(f"Original action (first 5 values): {dataset[0]['action'][:5]}")
        print(f"Predicted action (first 5 values): {pred_action[0].cpu().numpy()[:5]}")


if __name__ == "__main__":
    main()