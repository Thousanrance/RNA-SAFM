"""
计算binding score的Z-score归一化值，并加入到dataset中
"""

import torch
from pathlib import Path
import matplotlib.pyplot as plt

def main():
    dataset_path = Path("/path/to/logs/gnn_train/runs/timestamp/checkpoints/extract_struct_token_labels/seed42/K64/PRI30k_dataset_with_struct_token_labels.pt")
    print("Loading dataset from:", dataset_path)
    datset = torch.load(dataset_path, mmap=True, weights_only=False)
    print("Dataset loaded successfully.")

    # 提取binding score
    binding_scores_train = []
    for split in ["train"]:
        for item in datset[split]:
            score = item['binding_score']
            if score is not None:
                if split == "train":
                    binding_scores_train.append(score)
            else:
                print(f"Warning: Missing binding score for item in {split} split. Item keys: {item.keys()}")

    # 只用训练集计算Z-score归一化参数
    scores_tensor = torch.tensor(binding_scores_train, dtype=torch.float32)
    mean = scores_tensor.mean().item()
    std = scores_tensor.std(unbiased=False).item()

    # 将归一化的binding score加入到dataset中
    for split in ["train", "val"]:
        for item in datset[split]:
            score = item["binding_score"]
            z_score = (score - mean) / std if std > 0 else 0.0
            item["binding_score_norm"] = z_score

    # 保存新的dataset
    new_dataset_path = dataset_path.parent / f"{dataset_path.stem}_with_norm_binding_score.pt"
    torch.save(datset, new_dataset_path)
    print(f"Dataset with normalized binding scores saved to: {new_dataset_path}")

    # 绘制归一化前后的binding score分布小提琴图，将归一化后的threshold数值标在图中（红点表示），归一化前的threshold为0.0，归一化后的threshold为(0.0 - mean) / std
    fig_save_dir = dataset_path.parent

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.violinplot([item["binding_score"] for split in ["train", "val"] for item in datset[split] if item.get("binding_score", None) is not None])
    plt.axhline(0.0, color="red", linestyle="--", label="Original Threshold (0.0)")
    plt.legend()
    plt.title("Original Binding Scores")
    plt.subplot(1, 2, 2)
    plt.violinplot([item["binding_score_norm"] for split in ["train", "val"] for item in datset[split] if item.get("binding_score_norm", None) is not None])
    plt.axhline((0.0 - mean) / std, color="red", linestyle="--", label=f"Normalized Threshold ({(0.0 - mean) / std:.4f})")
    plt.legend()
    plt.title("Normalized Binding Scores (Z-score)")
    plt.tight_layout()
    plt.savefig(fig_save_dir / f"binding_scores_distribution.png")
    print(f"Binding score distribution plot saved to: {fig_save_dir / f'binding_scores_distribution.png'}")

if __name__ == "__main__":
    main()