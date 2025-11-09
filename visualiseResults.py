import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ast
import seaborn as sns
import os

result_path = "poisoning_results/"
save_folder = "visualisations/"

classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

# Load summary CSV
summary_file = os.path.join(result_path, "poisoning_results_summary.csv")
df = pd.read_csv(summary_file)

# Convert confusion matrices to arrays for averaging
df["ConfusionMatrixArray"] = df["AvgConfusionMatrix"].apply(lambda x: np.array(ast.literal_eval(x)))

# Group by poison fraction to average multiple runs
def average_confusion_matrices(confusionMatrix):
    confusion = np.stack(confusionMatrix.values)
    return np.mean(confusion, axis=0)

df_grouped = df.groupby("PoisonFraction").agg({
    "MeanTestAcc": "mean",
    "StdTestAcc": "std",
    "MeanF1": "mean",
    "StdF1": "std",
    "ConfusionMatrixArray": average_confusion_matrices
}).reset_index()

# get arrays for plotting
poison_levels = df_grouped["PoisonFraction"].values
mean_acc = df_grouped["MeanTestAcc"].values
std_acc = df_grouped["StdTestAcc"].values
mean_f1 = df_grouped["MeanF1"].values
std_f1 = df_grouped["StdF1"].values

# accuracy vs poison fraction
plt.figure(figsize=(7, 5))
plt.errorbar(poison_levels, mean_acc, yerr=std_acc, fmt='-o', capsize=5, color='steelblue', linewidth=2, markersize=6)
plt.title("Test Accuracy vs Poison Fraction", fontsize=14, fontweight='bold')
plt.xlabel("Poison Fraction", fontsize=12)
plt.ylabel("Test Accuracy (%)", fontsize=12)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(save_folder, "accuracy_vs_poison.png"), dpi=300, bbox_inches='tight')
plt.close()

# f1 Score vs Poison Fraction
plt.figure(figsize=(7, 5))
plt.errorbar(poison_levels, mean_f1, yerr=std_f1, fmt='-o', capsize=5, color='darkorange', linewidth=2, markersize=6)
plt.title("F1 Score vs Poison Fraction", fontsize=14, fontweight='bold')
plt.xlabel("Poison Fraction", fontsize=12)
plt.ylabel("F1 Score", fontsize=12)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(save_folder, "f1_vs_poison.png"), dpi=300, bbox_inches='tight')
plt.close()

# Precision & Recall per class (averaged over runs)
for idx, row in df_grouped.iterrows():
    poison_fraction = row["PoisonFraction"]
    cm = row["ConfusionMatrixArray"]
    
    # Compute precision and recall
    precision_per_class = np.diag(cm) / np.sum(cm, axis=0)
    recall_per_class = np.diag(cm) / np.sum(cm, axis=1)

    x = np.arange(len(classes))
    width = 0.35

    plt.figure(figsize=(12, 6))
    plt.bar(x - width/2, precision_per_class, width, label="Precision", color='royalblue', alpha=0.8)
    plt.bar(x + width/2, recall_per_class, width, label="Recall", color='tomato', alpha=0.8)
    plt.xticks(x, classes, rotation=45, ha='right', fontsize=10)
    plt.yticks(fontsize=10)
    plt.title(f"Precision & Recall per Class (Poison {float(poison_fraction)*100:.1f}%)", fontsize=14, fontweight='bold')
    plt.xlabel("Class", fontsize=12)
    plt.ylabel("Score", fontsize=12)
    plt.ylim(0, 1)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(save_folder, f"precision_recall_{poison_fraction}.png"), dpi=300, bbox_inches='tight')
    plt.close()

# 4. Average Confusion Matrices (normalised)
for idx, row in df_grouped.iterrows():
    cm = row["ConfusionMatrixArray"]
    poison = row["PoisonFraction"]

    # Raw counts
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt=".1f", cmap="Blues", 
                xticklabels=classes, yticklabels=classes,
                cbar_kws={'label': 'Count'})
    plt.title(f"Average Confusion Matrix (Poison {poison*100:.1f}%)", fontsize=14, fontweight='bold')
    plt.xlabel("Predicted", fontsize=12)
    plt.ylabel("True", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_folder, f"confusion_matrix_{poison}.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # normalised by true labels
    cm_normalised = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_normalised = np.nan_to_num(cm_normalised)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalised, annot=True, fmt=".2f", cmap="Blues", 
                xticklabels=classes, yticklabels=classes,
                cbar_kws={'label': 'Fraction'})
    plt.title(f"Normalised Confusion Matrix (Poison {poison*100:.1f}%)", fontsize=14, fontweight='bold')
    plt.xlabel("Predicted", fontsize=12)
    plt.ylabel("True", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_folder, f"confusion_matrix_normalised_{poison}.png"), dpi=300, bbox_inches='tight')
    plt.close()

# training curves 
epoch_file = os.path.join(result_path, "poisoning_epoch_metrics.csv")
if os.path.exists(epoch_file):
    df_epoch = pd.read_csv(epoch_file)
    
    for poison in poison_levels:
        df_subset = df_epoch[df_epoch["PoisonFraction"] == poison]
        
        # Compute mean and std per epoch across runs
        mean_train_loss = df_subset.groupby("Epoch")["TrainLoss"].mean()
        std_train_loss = df_subset.groupby("Epoch")["TrainLoss"].std()
        mean_train_acc = df_subset.groupby("Epoch")["TrainAcc"].mean()
        std_train_acc = df_subset.groupby("Epoch")["TrainAcc"].std()
        epochs = mean_train_loss.index.values
        
        plt.figure(figsize=(10, 4))
        
        # Training Loss
        plt.subplot(1, 2, 1)
        plt.plot(epochs, mean_train_loss, color='steelblue', linewidth=2, label="Mean Loss")
        plt.fill_between(epochs, mean_train_loss - std_train_loss, mean_train_loss + std_train_loss,
                         color='steelblue', alpha=0.2, label="±1 Std")
        plt.title(f"Training Loss (Poison {poison*100:.1f}%)")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.grid(alpha=0.3)
        plt.legend()
        
        # Training Accuracy
        plt.subplot(1, 2, 2)
        plt.plot(epochs, mean_train_acc, color='darkorange', linewidth=2, label="Mean Accuracy")
        plt.fill_between(epochs, mean_train_acc - std_train_acc, mean_train_acc + std_train_acc,
                         color='darkorange', alpha=0.2, label="±1 Std")
        plt.title(f"Training Accuracy (Poison {poison*100:.1f}%)")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.grid(alpha=0.3)
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_folder, f"training_curves_avg_{poison}.png"), dpi=300, bbox_inches='tight')
        plt.close()

# Combined Training Curves across Poison Fractions
if os.path.exists(epoch_file):
    df_epoch = pd.read_csv(epoch_file)
    
    # Training Loss
    plt.figure(figsize=(10, 5))
    for poison in poison_levels:
        df_subset = df_epoch[df_epoch["PoisonFraction"] == poison]
        mean_train_loss = df_subset.groupby("Epoch")["TrainLoss"].mean()
        std_train_loss = df_subset.groupby("Epoch")["TrainLoss"].std()
        epochs = mean_train_loss.index.values
        
        plt.plot(epochs, mean_train_loss, label=f"{poison*100:.1f}% Poison")
        plt.fill_between(epochs, mean_train_loss - std_train_loss, mean_train_loss + std_train_loss, alpha=0.2)
    
    plt.title("Training Loss vs Epoch (All Poison Fractions)", fontsize=14, fontweight='bold')
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_folder, "training_loss_all_poison.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Training Accuracy
    plt.figure(figsize=(10, 5))
    for poison in poison_levels:
        df_subset = df_epoch[df_epoch["PoisonFraction"] == poison]
        mean_train_acc = df_subset.groupby("Epoch")["TrainAcc"].mean()
        std_train_acc = df_subset.groupby("Epoch")["TrainAcc"].std()
        epochs = mean_train_acc.index.values
        
        plt.plot(epochs, mean_train_acc, label=f"{poison*100:.1f}% Poison")
        plt.fill_between(epochs, mean_train_acc - std_train_acc, mean_train_acc + std_train_acc, alpha=0.2)
    
    plt.title("Training Accuracy vs Epoch (All Poison Fractions)", fontsize=14, fontweight='bold')
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Accuracy (%)", fontsize=12)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_folder, "training_acc_all_poison.png"), dpi=300, bbox_inches='tight')
    plt.close()

print(f"All averaged plots saved to folder: {save_folder}")
