import lerobot
import torch
import sys

# Option 1: Load using lerobot's load_dataset function
dataset = lerobot.load_dataset("lerobot/aloha_sim_insertion_human")

# See what's in it
print(f"Dataset keys: {list(dataset.keys())}")
print(f"Number of episodes: {len(dataset['episode_index'])}")

# Check the statistics
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
lerobot_dataset = LeRobotDataset("lerobot/aloha_sim_insertion_human")
print(f"Stats: {lerobot_dataset.stats}")

# Print Python info
print('Python %s on %s' % (sys.version, sys.platform))