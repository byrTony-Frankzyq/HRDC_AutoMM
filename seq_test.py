import pandas as pd
import json
import os
from autogluon.multimodal import MultiModalPredictor
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score

# 定义模型配置文件和测试数据文件
models_config_file = 'path.json'
input_csv = 'test_split_gt.csv'
output_txt_file = 'output.txt'
output_json_file = 'output.json'

# --- 步骤 1: 加载模型路径 ---
try:
    with open(models_config_file, 'r') as f:
        model_paths = json.load(f)
except FileNotFoundError:
    print(f"错误: 未找到模型配置文件 '{models_config_file}'。请先创建该文件。")
    exit()

# --- 步骤 2: 加载测试数据 ---
try:
    df = pd.read_csv(input_csv)
    target_col = df['Hypertensive'].values
except FileNotFoundError:
    print(f"错误: 未找到测试数据文件 '{input_csv}'。")
    exit()

# --- 步骤 3: 循环评估并保存结果 ---
results = {}
with open(output_txt_file, 'w') as f_txt:
    print(f"共找到 {len(model_paths)} 个模型进行评估...")
    f_txt.write(f"共找到 {len(model_paths)} 个模型进行评估...\n\n")

    for model_name, model_path in model_paths.items():
        print(f"--- 正在处理模型: {model_name} ---")
        f_txt.write(f"--- 模型: {model_name} ---\n")
        f_txt.write(f"路径: {model_path}\n")

        # 加载预训练的MultiModalPredictor
        try:
            predictor = MultiModalPredictor.load(model_path)
        except Exception as e:
            print(f"加载模型失败: {e}\n")
            f_txt.write("加载模型失败\n\n")
            continue

        # 进行预测
        print("正在进行预测...")
        pred_col = predictor.predict(df, as_pandas=True).values

        # 计算评估指标
        val_kappa = cohen_kappa_score(target_col, pred_col)
        val_f1 = f1_score(target_col, pred_col)
        # 特异性 (Specificity) 是对负类（标签为0）的召回率
        val_specificity = recall_score(target_col, pred_col,pos_label=0)
        avg_score = (val_kappa + val_f1 + val_specificity) / 3.0

        # 在控制台打印结果
        print(f"Cohen's Kappa:    {val_kappa:.4f}")
        print(f"F1-Score (P):     {val_f1:.4f}")
        print(f"Specificity (N):  {val_specificity:.4f}")
        print(f"Average Score:    {avg_score:.4f}\n")

        # 将结果写入文本文件
        f_txt.write(f"Cohen's Kappa:    {val_kappa:.4f}\n")
        f_txt.write(f"F1-Score (P):     {val_f1:.4f}\n")
        f_txt.write(f"Specificity (N):  {val_specificity:.4f}\n")
        f_txt.write(f"Average Score:    {avg_score:.4f}\n\n")

        # 存储结果用于JSON输出
        results[model_name] = {
            "path": model_path,
            "metrics": {
                "Cohen's Kappa": val_kappa,
                "F1-Score (P)": val_f1,
                "Specificity (N)": val_specificity,
                "Average Score": avg_score
            }
        }

# --- 步骤 4: 将所有结果写入JSON文件 ---
with open(output_json_file, 'w') as f_json:
    json.dump(results, f_json, indent=4)

print(f"评估完成！结果已保存至 '{output_txt_file}' 和 '{output_json_file}'。")