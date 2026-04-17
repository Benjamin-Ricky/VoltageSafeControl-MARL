#!/bin/bash

# MAPDN 消融实验自动化脚本

MODEL="qwen2.5:32b"
SCENARIO="case33_3min_final"

echo "开始运行 MAPDN 消融实验..."

# -----------------------------------------------------------------------------
# 实验一: 去掉 Judge (w/o Judge)
# -----------------------------------------------------------------------------
echo ">>> 正在运行消融实验: w/o Judge..."
python MAPDN/llm_policy_optimizer.py \
    --model-type ollama \
    --model $MODEL \
    --scenario $SCENARIO \
    --num-candidates 3 \
    --save-path ./results_ablation_no_judge \
    --use-memory \
    --use-reflection

# -----------------------------------------------------------------------------
# 实验二: 去掉多候选 (w/o Multi-Candidate)
# -----------------------------------------------------------------------------
echo ">>> 正在运行消融实验: w/o Multi-Candidate..."
python MAPDN/llm_policy_optimizer.py \
    --model-type ollama \
    --model $MODEL \
    --scenario $SCENARIO \
    --num-candidates 1 \
    --save-path ./results_ablation_no_multicandidate \
    --use-memory \
    --use-reflection \
    --judge-model-path /home/rag/code/test_cy/MAPDN/saves/Qwen1.5-7B-Chat/lora/train_2026-03-12-15-43-54/

# -----------------------------------------------------------------------------
# 实验三: 去掉记忆与进化 (w/o Memory & Evolution)
# -----------------------------------------------------------------------------
echo ">>> 正在运行消融实验: w/o Memory & Evolution..."
python MAPDN/llm_policy_optimizer.py \
    --model-type ollama \
    --model $MODEL \
    --scenario $SCENARIO \
    --num-candidates 3 \
    --save-path ./results_ablation_no_memory \
    --judge-model-path /home/rag/code/test_cy/MAPDN/saves/Qwen1.5-7B-Chat/lora/train_2026-03-12-15-43-54/

echo "所有消融实验已完成！"
