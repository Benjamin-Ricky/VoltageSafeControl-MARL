#!/bin/bash

# MAPDN 对比实验自动化脚本

MODEL="qwen2.5:32b"
SCENARIO="case33_3min_final"
NUM_CANDIDATES=3
ITERATIONS=5
EPISODES=3

echo "开始运行 MAPDN 对比实验..."

# -----------------------------------------------------------------------------
# Baseline 1: 纯 LLM (无 Memory, 无 Reflection, 无 Judge)
# -----------------------------------------------------------------------------
echo ">>> 正在运行 Baseline 1: Pure LLM..."
python MAPDN/llm_policy_optimizer.py \
    --model-type ollama \
    --model $MODEL \
    --scenario $SCENARIO \
    --num-candidates 1 \
    --save-path ./results_baseline1_pure_llm \
    --test-episodes $EPISODES \
    --max-iterations $ITERATIONS

# -----------------------------------------------------------------------------
# Baseline 2: 仅动态 Prompt 反思 (无 Memory, 有 Reflection, 无 Judge)
# -----------------------------------------------------------------------------
echo ">>> 正在运行 Baseline 2: Reflection Only..."
python MAPDN/llm_policy_optimizer.py \
    --model-type ollama \
    --model $MODEL \
    --scenario $SCENARIO \
    --num-candidates 1 \
    --save-path ./results_baseline2_reflection \
    --use-reflection \
    --test-episodes $EPISODES \
    --max-iterations $ITERATIONS

# -----------------------------------------------------------------------------
# Baseline 3: 记忆 + 反思 (有 Memory, 有 Reflection, 无 Judge)
# -----------------------------------------------------------------------------
echo ">>> 正在运行 Baseline 3: Memory + Reflection..."
python MAPDN/llm_policy_optimizer.py \
    --model-type ollama \
    --model $MODEL \
    --scenario $SCENARIO \
    --num-candidates 1 \
    --save-path ./results_baseline3_memory_reflection \
    --use-memory \
    --use-reflection \
    --test-episodes $EPISODES \
    --max-iterations $ITERATIONS

# -----------------------------------------------------------------------------
# Proposed Method: 完整方案 (Memory + Reflection + Fine-tuned Judge)
# -----------------------------------------------------------------------------
echo ">>> 正在运行 Proposed Method: Full Pipeline..."
python MAPDN/llm_policy_optimizer.py \
    --model-type ollama \
    --model $MODEL \
    --scenario $SCENARIO \
    --num-candidates $NUM_CANDIDATES \
    --save-path ./results_proposed_method \
    --use-memory \
    --use-reflection \
    --judge-model-path /home/rag/code/test_cy/MAPDN/saves/Qwen1.5-7B-Chat/lora/train_2026-03-12-15-43-54/ \
    --test-episodes $EPISODES \
    --max-iterations $ITERATIONS

echo "所有实验已完成！数据已保存至各自目录。"
