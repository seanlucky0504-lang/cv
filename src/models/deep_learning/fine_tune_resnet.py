"""Fine-tune a pre-trained ResNet model on the PlantDoc dataset."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s - %(message)s")


@dataclass
class FineTuneConfig:
    data_dir: Path
    output_dir: Path
    architecture: str = "resnet18"
    epochs: int = 15
    batch_size: int = 32
    learning_rate: float = 1e-4
    num_workers: int = 4
    freeze_backbone: bool = False


SUPPORTED_MODELS = {
    "resnet18": models.resnet18,
    "resnet50": models.resnet50,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("reports/deep_learning"))
    parser.add_argument("--arch", choices=SUPPORTED_MODELS.keys(), default="resnet18")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze convolutional layers and train only the head.")
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def build_dataloaders(data_dir: Path, batch_size: int, num_workers: int) -> tuple[DataLoader, DataLoader]:
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    val_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])

    train_dataset = datasets.ImageFolder(data_dir / "train", transform=train_transforms)
    val_dataset = datasets.ImageFolder(data_dir / "val", transform=val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader


def initialise_model(arch: str, num_classes: int, freeze_backbone: bool) -> nn.Module:
    model_fn = SUPPORTED_MODELS[arch]
    model = model_fn(weights="DEFAULT")
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    if freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("fc"):
                param.requires_grad = False
    return model


def train(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, config: FineTuneConfig, device: torch.device) -> list[dict]:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=config.learning_rate)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    history = []
    best_acc = 0.0

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        val_loss, val_accuracy = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_accuracy)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        })

        logging.info(
            "[%s] Epoch %d/%d - train_loss: %.4f - val_loss: %.4f - val_acc: %.3f",
            config.architecture,
            epoch,
            config.epochs,
            train_loss,
            val_loss,
            val_accuracy,
        )

        if val_accuracy > best_acc:
            best_acc = val_accuracy
            torch.save(model.state_dict(), config.output_dir / f"{config.architecture}_best.pt")

    return history


def evaluate(model: nn.Module, loader: DataLoader, criterion, device: torch.device) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss_sum += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
    avg_loss = loss_sum / len(loader.dataset)
    accuracy = correct / len(loader.dataset)
    return avg_loss, accuracy


def main() -> None:
    args = parse_args()
    config = FineTuneConfig(
        data_dir=args.data,
        output_dir=args.output,
        architecture=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_workers=args.num_workers,
        freeze_backbone=args.freeze_backbone,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("Using device: %s", device)

    train_loader, val_loader = build_dataloaders(config.data_dir, config.batch_size, config.num_workers)
    num_classes = len(train_loader.dataset.classes)

    model = initialise_model(config.architecture, num_classes, config.freeze_backbone).to(device)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    history = train(model, train_loader, val_loader, config, device)
    history_path = config.output_dir / f"{config.architecture}_history.json"
    history_path.write_text(json.dumps(history, indent=2))
    logging.info("Fine-tuning complete. Results saved to %s", config.output_dir)


if __name__ == "__main__":
    main()
