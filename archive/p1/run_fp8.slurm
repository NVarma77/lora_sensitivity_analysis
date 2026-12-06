#!/bin/bash
#SBATCH --job-name=qwen_fp8_run
#SBATCH --partition=gh200       # 这里填 GH200 对应的实际队列名
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00         # 预计运行 1 小时

# 激活你的环境（如果需要的话，比如 conda activate xxx）

# 下面这行换成你之前跑实验的实际命令，比如：
python dipdesk_p1_pilot.py --precision fp8 --rank 32

