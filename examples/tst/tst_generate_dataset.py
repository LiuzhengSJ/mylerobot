#!/usr/bin/env python3
'''
debug on 27 Feb - Ultimate Fixed Version (PyArrow String Dtype)
'''
import shutil
import numpy as np
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

import os
os.environ['LEROBOT_VIDEO_BACKEND'] = 'pyav'

# --------------------------
# 1. Configuration
# --------------------------
DATASET_REPO_ID = "nicacart/sim_harvest"
# Defines where the dataset will be built locally
LOCAL_DIR = Path.home() / ".cache/huggingface/lerobot/datasets" / DATASET_REPO_ID

# Clean up previous run if exists (to avoid appending to old data)
if LOCAL_DIR.exists():
    shutil.rmtree(LOCAL_DIR)

# --------------------------
# 2. Define Features (LeRobot Schema)
# --------------------------
# Note: LeRobot typically uses (Channel, Height, Width) for images in features,
# but expects (Height, Width, Channel) when adding frames via Python.
FEATURES = {
    "action": {"dtype": "float32", "shape": (4,), "names": ["vx", "vy", "vz", "omega"]},
    "observation.state": {"dtype": "float32", "shape": (6,), "names": ["j1", "j2", "j3", "j4", "j5", "j6"]},
    "observation.images.main": {"dtype": "video", "shape": (3, 224, 224), "names": ["channel", "height", "width"]},
    "language_instruction": {"dtype": "string", "shape": (1,)},
}

# --------------------------
# 3. Create Dataset Container
# --------------------------
# This initializes the structure on disk
dataset = LeRobotDataset.create(
    repo_id=DATASET_REPO_ID,
    fps=10,
    root=LOCAL_DIR,
    features=FEATURES,
    robot_type="realman",  # Optional metadata
)

# --------------------------
# 4. Generate & Write Data
# --------------------------
print("Generating and writing data...")

num_episodes = 2
frames_per_episode = 50
task_instruction = "Harvest the strawberry"
# task_instruction = np.array(["Harvest the strawberry"], dtype=np.str_)

for episode_idx in range(num_episodes):
    for frame_idx in range(frames_per_episode):
        action = np.random.uniform(-0.1, 0.1, size=4).astype(np.float32)
        state = np.random.uniform(0, 1, size=6).astype(np.float32)
        image = np.random.randint(0, 255, size=(224, 224, 3), dtype=np.uint8)

        # Ensure the key here matches the renamed feature
        global_index = episode_idx * frames_per_episode + frame_idx

        frame = {
            "action": action,
            "observation.state": state,
            "observation.images.main": image,
            "language_instruction": task_instruction,
            "task": task_instruction,  # REQUIRED in frame
        }
        dataset.add_frame(frame)

    dataset.save_episode()

# --------------------------
# 5. Finalize
# --------------------------
print("Finalizing dataset (calculating stats & compressing video)...")
dataset.finalize()

print(f"Success! Dataset created at: {LOCAL_DIR}")
print(f"Total Frames: {dataset.meta.total_frames}")
print(f"Stats computed: {list(dataset.meta.stats.keys())}")

# --------------------------
# 6. Validate Loading (With PyAV Backend)
# --------------------------
print("\n=== Validating Dataset Loading ===")
loaded_dataset = LeRobotDataset(
    repo_id=DATASET_REPO_ID,
    root=LOCAL_DIR,
    download_videos=False,  # Skip video loading (avoids torchcodec entirely)
    video_backend="pyav",   # Force pyav backend
    force_cache_sync=False, # Use local files (no internet)
)

# Print validation details
sample = loaded_dataset[0]
print(f"Dataset loaded successfully!")
print(f"Action shape: {sample['action'].shape} (expected (4,))")
print(f"State shape: {sample['observation.state'].shape} (expected (6,))")
print(f"Task instruction: {sample['task'][0]} (expected 'Harvest the strawberry')")
print(f"Language instruction: {sample['language_instruction'][0]} (expected 'Harvest the strawberry')")
print(f"Total loaded frames: {len(loaded_dataset)} (expected 100)")

