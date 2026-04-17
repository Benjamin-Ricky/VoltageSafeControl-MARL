#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MAPDN 超参数配置表生成工具 (generate_hyperparam_table.py)

功能：
1. 定义所有关键超参数及其描述。
2. 生成 Markdown 和 LaTeX 格式的表格。
"""

import pandas as pd

# 定义超参数及其描述和默认值
HYPERPARAMETERS = [
    # LLM & Policy
    {"Category": "LLM & Policy", "Parameter": "`model_type`", "Description": "LLM backend type", "Default Value": "`ollama`"},
    {"Category": "LLM & Policy", "Parameter": "`model`", "Description": "LLM model name", "Default Value": "`qwen2.5:32b`"},
    {"Category": "LLM & Policy", "Parameter": "`num_candidates`", "Description": "Number of candidates per step", "Default Value": "`3`"},
    {"Category": "LLM & Policy", "Parameter": "`temperature`", "Description": "Sampling temperature for diversity", "Default Value": "`0.8`"},
    
    # Fine-tuned Judge
    {"Category": "Fine-tuned Judge", "Parameter": "`judge_model_path`", "Description": "Path to LoRA weights for the Judge model", "Default Value": "`/saves/Qwen1.5-7B-Chat/...`"},
    {"Category": "Fine-tuned Judge", "Parameter": "`judge_temperature`", "Description": "Sampling temperature for Judge's decision", "Default Value": "`0.1`"},

    # Memory & Evolution
    {"Category": "Memory & Evolution", "Parameter": "`use_memory`", "Description": "Enable the memory system", "Default Value": "`True`"},
    {"Category": "Memory & Evolution", "Parameter": "`use_reflection`", "Description": "Enable the reflection loop between iterations", "Default Value": "`True`"},
    {"Category": "Memory & Evolution", "Parameter": "`local_memory_interval`", "Description": "Step interval for local memory and prompt updates", "Default Value": "`50`"},
    {"Category": "Memory & Evolution", "Parameter": "`global_memory_interval`", "Description": "Step interval for global memory (vector DB) updates", "Default Value": "`100`"},
    {"Category": "Memory & Evolution", "Parameter": "`axiom_trigger_threshold`", "Description": "Reward improvement threshold for axiom extraction", "Default Value": "`30%`"},
    {"Category": "Memory & Evolution", "Parameter": "`embedding_model`", "Description": "Embedding model for the vector database", "Default Value": "`nomic-embed-text`"},

    # Training & Evaluation
    {"Category": "Training & Evaluation", "Parameter": "`scenario`", "Description": "Grid environment scenario being used", "Default Value": "`case33_3min_final`"},
    {"Category": "Training & Evaluation", "Parameter": "`max_iterations`", "Description": "Total number of optimization iterations", "Default Value": "`5`"},
    {"Category": "Training & Evaluation", "Parameter": "`num_test_episodes`", "Description": "Number of evaluation episodes per iteration", "Default Value": "`3`"},
    {"Category": "Training & Evaluation", "Parameter": "`max_steps_per_episode`", "Description": "Maximum number of steps per episode", "Default Value": "`50`"},
]

def main():
    df = pd.DataFrame(HYPERPARAMETERS)

    # 生成 Markdown 表格
    md_table = df.to_markdown(index=False)
    print("\n" + "="*100)
    print("超参数配置表 (Markdown 格式)")
    print("="*100)
    print(md_table)
    print("="*100 + "\n")

    # 生成 LaTeX 表格
    # 为了更好的可读性，我们将 Category 作为分组
    df_latex = df.copy()
    df_latex['Category'] = df_latex['Category'].where(~df_latex['Category'].duplicated(), '')
    latex_table = df_latex.to_latex(index=False, 
                                     caption="Hyperparameter Configuration for MAPDN Framework", 
                                     label="tab:hyperparams",
                                     column_format='lp{5cm}l',
                                     longtable=True)
    
    # 替换一些 LaTeX 不兼容的字符
    latex_table = latex_table.replace('_', '\\_')

    print("\n" + "="*100)
    print("超参数配置表 (LaTeX 格式)")
    print("="*100)
    print(latex_table)
    print("="*100 + "\n")

if __name__ == "__main__":
    main()
