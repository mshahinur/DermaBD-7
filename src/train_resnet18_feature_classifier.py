from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from torch import optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, models, transforms
from tqdm import tqdm

from common import (
    ensure_dir,
    save_classification_report,
    save_confusion_matrix,
    save_json,
    save_training_curves,
)


class FeatureClassifier(nn.Module):
    def __init__(self, input_size: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def build_loader(path: str, batch_size: int, shuffle: bool) -> tuple[datasets.ImageFolder, DataLoader]:
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    dataset = datasets.ImageFolder(root=path, transform=transform)
    return dataset, DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def extract_features(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    features, labels = [], []
    model.eval()
    with torch.no_grad():
        for inputs, target in tqdm(loader, desc="Extracting ResNet-18 features"):
            inputs = inputs.to(device)
            outputs = model(inputs)
            features.append(outputs.cpu().view(outputs.size(0), -1))
            labels.append(target)
    return torch.cat(features, dim=0), torch.cat(labels, dim=0)


def evaluate(model: nn.Module, dataset: TensorDataset, criterion: nn.Module, device: torch.device, batch_size: int) -> tuple[float, float, list[int], list[int]]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    losses, y_true, y_pred = [], [], []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            losses.append(loss.item())
            predictions = outputs.argmax(1)
            y_true.extend(targets.cpu().numpy().tolist())
            y_pred.extend(predictions.cpu().numpy().tolist())
    return sum(losses) / max(len(losses), 1), accuracy_score(y_true, y_pred), y_true, y_pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResNet-18 feature classifier baseline.")
    parser.add_argument("--train-dir", required=True, help="Training directory arranged by class.")
    parser.add_argument("--test-dir", required=True, help="Testing directory arranged by class.")
    parser.add_argument("--output-dir", default="outputs/resnet18", help="Output directory.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset, train_image_loader = build_loader(args.train_dir, args.batch_size, shuffle=True)
    test_dataset, test_image_loader = build_loader(args.test_dir, args.batch_size, shuffle=False)
    class_names = train_dataset.classes

    weights = models.ResNet18_Weights.DEFAULT
    resnet18 = models.resnet18(weights=weights)
    feature_extractor = torch.nn.Sequential(*list(resnet18.children())[:-1]).to(device)

    train_features, train_labels = extract_features(feature_extractor, train_image_loader, device)
    test_features, test_labels = extract_features(feature_extractor, test_image_loader, device)

    train_tensor_dataset = TensorDataset(train_features, train_labels)
    test_tensor_dataset = TensorDataset(test_features, test_labels)
    train_loader = DataLoader(train_tensor_dataset, batch_size=args.batch_size, shuffle=True)

    model = FeatureClassifier(input_size=train_features.shape[1], num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    history = {"train_loss": [], "train_accuracy": [], "test_loss": [], "test_accuracy": []}

    for epoch in range(args.epochs):
        model.train()
        losses, y_true, y_pred = [], [], []
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            y_true.extend(targets.cpu().numpy().tolist())
            y_pred.extend(outputs.argmax(1).detach().cpu().numpy().tolist())

        train_loss = sum(losses) / max(len(losses), 1)
        train_acc = accuracy_score(y_true, y_pred)
        test_loss, test_acc, _, _ = evaluate(model, test_tensor_dataset, criterion, device, args.batch_size)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_accuracy"].append(test_acc)
        print(f"Epoch {epoch + 1}/{args.epochs} - train_loss={train_loss:.4f} train_acc={train_acc:.4f} test_loss={test_loss:.4f} test_acc={test_acc:.4f}")

    _, _, y_true, y_pred = evaluate(model, test_tensor_dataset, criterion, device, args.batch_size)
    save_classification_report(y_true, y_pred, class_names, output_dir)
    save_confusion_matrix(y_true, y_pred, class_names, output_dir)
    save_training_curves(history, output_dir)
    save_json({"class_names": class_names, "history": history}, output_dir / "metrics.json")
    torch.save(model.state_dict(), Path(output_dir) / "resnet18_feature_classifier.pth")


if __name__ == "__main__":
    main()
