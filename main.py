import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import random, csv, numpy as np

# path to store the results
result_path = 'poisoning_results/'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def poison_labels(dataset, poison_fraction=0.0):
    if poison_fraction == 0.0:
        return 0
    num_samples = len(dataset)
    n_poison = int(num_samples * poison_fraction)
    indices = random.sample(range(num_samples), n_poison)
    for idx in indices:
        true_label = dataset.targets[idx]
        new_label = random.choice([l for l in range(10) if l != true_label])
        dataset.targets[idx] = new_label
    return n_poison

def train_and_evaluate(poison_fraction=0.0, epochs=5, batch_size=64, run_id=0):
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    poison_labels(trainset, poison_fraction)

    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False)

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    train_losses, test_losses, train_accs, test_accs = [], [], [], []
    precision_per_class, recall_per_class = [], []

    # Track only training performance during epochs
    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct / total

        train_losses.append(train_loss)
        train_accs.append(train_acc)

        print(f"Poison {poison_fraction*100:.1f}%, Run {run_id}, Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% ")

    # Perform evaluation after all epochs are done
    model.eval()
    test_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_loss /= len(test_loader)
    test_acc = 100. * correct / total
    f1 = f1_score(all_labels, all_preds, average='macro')

    # Append final test loss and accuracy to their respective lists
    test_losses.append(test_loss)
    test_accs.append(test_acc)

    # Precision & Recall per class
    precision = precision_score(all_labels, all_preds, average=None)
    recall = recall_score(all_labels, all_preds, average=None)

    precision_per_class.append(precision)
    recall_per_class.append(recall)

    # Save the results after all epochs
    csv_file = result_path + f'poisoning_precision_recall_{poison_fraction}.csv'
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["PoisonFraction", "Run", "Epoch", "PrecisionPerClass", "RecallPerClass"])
        writer.writerow([poison_fraction, run_id+1, epochs, precision.tolist(), recall.tolist()])

    print(f"[Poison {poison_fraction*100:.1f}% | Run {run_id}] "
          f"Final Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}% | "
          f"F1: {f1:.3f} | Precision: {np.mean(precision):.3f} | Recall: {np.mean(recall):.3f}")

    # Gets the confusion matrix for final epoch
    conf_matrix = confusion_matrix(all_labels, all_preds)

    return {
        "poison_fraction": poison_fraction,
        "train_losses": train_losses,
        "test_losses": test_losses,
        "train_accs": train_accs,
        "test_accs": test_accs,
        "final_f1": f1,
        "precision_per_class": precision_per_class,
        "recall_per_class": recall_per_class,
        "confusion_matrix": conf_matrix
    }

# Parameters
poison_levels = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]
num_runs = 4
epochs = 15
batch_size = 128

summary_results = []
epoch_results = []

# Run for each poison level
for p in poison_levels:
    run_metrics = []
    print(f"\n=== Running {num_runs} trials for {p*100:.1f}% poisoning ===")

    for run_id in range(num_runs):
        result = train_and_evaluate(poison_fraction=p, epochs=epochs, batch_size=batch_size, run_id=run_id)
        run_metrics.append(result)

        # Save epoch-level results immediately after each run
        for epoch_idx in range(epochs):
            epoch_results.append([
                p, run_id+1, epoch_idx+1,
                result["train_losses"][epoch_idx],
                result["train_accs"][epoch_idx]
            ])

        # === save results every run ===
        # Append to epoch metrics CSV
        with open(result_path + "poisoning_epoch_metrics.csv", "a", newline="") as f:
            writer = csv.writer(f)
            if run_id == 0 and p == poison_levels[0]: # just creates the title for the csv so its easier to understand at the start
                writer.writerow(["PoisonFraction", "Run", "Epoch", "TrainLoss", "TrainAcc"])
                
            writer.writerows([
                [p, run_id+1, e+1, result["train_losses"][e], result["train_accs"][e]]
                for e in range(epochs)
            ])

        # Save or update summary results so far
        mean_acc = np.mean([r["test_accs"][-1] for r in run_metrics])
        std_acc = np.std([r["test_accs"][-1] for r in run_metrics])
        mean_f1 = np.mean([r["final_f1"] for r in run_metrics])
        std_f1 = np.std([r["final_f1"] for r in run_metrics])
        avg_conf_matrix = np.mean([r["confusion_matrix"] for r in run_metrics], axis=0)

        # Update and save summary CSV each run
        summary_results.append([p, mean_acc, std_acc, mean_f1, std_f1, avg_conf_matrix.tolist()])
        with open(result_path + "poisoning_results_summary.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["PoisonFraction", "MeanTestAcc", "StdTestAcc", "MeanF1", "StdF1", "AvgConfusionMatrix"])
            writer.writerows(summary_results)

        print(f"Saved results for run: {run_id+1}, for: {p*100:.1f}% poisoning")

