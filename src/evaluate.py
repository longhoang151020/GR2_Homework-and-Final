import matplotlib.pyplot as plt
from pathlib import Path

def plot_macro_f1(val_f1_scores, train_f1_scores=None, save_path="/mnt/data/sudent_feedback_sentiment/student-feedback-sentiment/image/marco_f1"):
    """
    Vẽ biểu đồ đường theo dõi Macro-F1 qua từng epoch.
    
    Tham số:
    - val_f1_scores (list[float]): Danh sách điểm Macro-F1 tập validation qua các epoch.
    - train_f1_scores (list[float], optional): Danh sách điểm Macro-F1 tập train (nếu có).
    - save_path (str | Path): Đường dẫn lưu file ảnh đầu ra.
    """
    epochs = list(range(1, len(val_f1_scores) + 1))

    plt.figure(figsize=(9, 5))

    # Vẽ đường Train Macro-F1 (nếu truyền vào)
    if train_f1_scores is not None:
        plt.plot(
            epochs, train_f1_scores,
            marker="s", linestyle="--", linewidth=2, color="#1f77b4",
            label="Train Macro-F1"
        )

    # Vẽ đường Validation Macro-F1
    plt.plot(
        epochs, val_f1_scores,
        marker="o", linestyle="-", linewidth=2.5, color="#2ca02c",
        label="Validation Macro-F1"
    )

    # Đánh dấu điểm đạt đỉnh (Best Epoch) trên tập Validation
    best_idx = val_f1_scores.index(max(val_f1_scores))
    best_epoch = epochs[best_idx]
    best_score = val_f1_scores[best_idx]

    plt.scatter([best_epoch], [best_score], color="#d62728", s=90, zorder=5)
    plt.annotate(
        f"Best: {best_score:.4f} (Epoch {best_epoch})",
        xy=(best_epoch, best_score),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        fontweight="bold",
        color="#d62728"
    )

    # Định dạng trục và tiêu đề
    plt.title("Diễn biến Macro-F1 qua từng Epoch", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Macro-F1 Score", fontsize=11)
    plt.xticks(epochs)  # Hiển thị đúng số nguyên từng epoch trên trục X
    all_scores = val_f1_scores + (train_f1_scores if train_f1_scores is not None else [])
    plt.ylim(max(0.0, min(all_scores) - 0.03), min(1.0, max(all_scores) + 0.04))
    plt.grid(True, linestyle=":", alpha=0.6)

    if train_f1_scores is not None:
        plt.legend(loc="lower right", frameon=True)

    plt.tight_layout()

    # Tạo thư mục nếu chưa có và lưu ảnh
    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_file, dpi=300)
    plt.close()

    print(f"Macro-F1 plot saved at: {save_file}")