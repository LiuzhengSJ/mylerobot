#!/usr/bin/env python3
"""训练ACT模型"""
import os
import sys
from pathlib import Path

# 设置离线模式
os.environ['HF_HUB_OFFLINE'] = '1'

# 添加lerobot到路径
lerobot_path = Path("/home/zl/ws_lerobot/lerobot")
if str(lerobot_path) not in sys.path:
    sys.path.append(str(lerobot_path))


def main():
    try:
        # 导入必要的模块
        from lerobot.scripts.train import main as train_main
        from lerobot.common.config_utils import load_config_from_args

        print("开始训练ACT模型...")

        # 训练参数
        args = [
            "--config-name", "act",
            f"dataset_repo_id=lerobot/aloha_sim_insertion_human",
            f"train.total_steps=1000",  # 小规模训练测试
            f"train.batch_size=8",
            f"train.eval_every=100",
            f"train.checkpoint_every=200",
            f"optim.lr=1e-4",
            f"optim.weight_decay=1e-4",
        ]

        # 加载配置
        config = load_config_from_args(args)

        # 开始训练
        train_main(config)

    except Exception as e:
        print(f"训练出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()