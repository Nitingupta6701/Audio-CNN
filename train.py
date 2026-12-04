import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio.transforms as T
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from model import AudioCNN


class ESC50Dataset(Dataset):
    """PyTorch Dataset wrapper for the local ESC-50 directory."""

    def __init__(
        self,
        data_dir,
        metadata_file,
        split="train",
        transform=None,
        max_samples: int | None = None,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        full_metadata = pd.read_csv(metadata_file)
        self.classes = sorted(full_metadata["category"].unique())
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        if split == "train":
            filtered = full_metadata[full_metadata["fold"] != 5]
        else:
            filtered = full_metadata[full_metadata["fold"] == 5]

        if max_samples is not None:
            filtered = filtered.iloc[:max_samples]

        self.metadata = filtered.copy()
        self.metadata["label"] = self.metadata["category"].map(self.class_to_idx)
        self.split = split
        self.transform = transform

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        audio_path = self.data_dir / "audio" / row["filename"]

        audio_data, _ = sf.read(audio_path, dtype="float32")
        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)

        waveform = torch.from_numpy(audio_data).unsqueeze(0)

        if self.transform:
            spectrogram = self.transform(waveform)
        else:
            spectrogram = waveform

        return spectrogram, int(row["label"])


def mixup_data(x, y):
    lam = np.random.beta(0.2, 0.2)

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def resolve_device(requested_device: str) -> torch.device:
    if requested_device != "auto":
        return torch.device(requested_device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(
    data_dir: Path,
    output_dir: Path,
    num_epochs: int = 100,
    batch_size: int = 32,
    lr: float = 0.0005,
    max_lr: float = 0.002,
    device_name: str = "auto",
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
):
    if not data_dir.exists():
        raise FileNotFoundError(
            f"ESC-50 dataset directory not found at '{data_dir}'. "
            "Clone https://github.com/karolpiczak/ESC-50 into ESC-50 first."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = output_dir / "tensorboard_logs" / f"run_{timestamp}"
    writer = SummaryWriter(str(log_dir))

    train_transform = nn.Sequential(
        T.MelSpectrogram(
            sample_rate=22050,
            n_fft=1024,
            hop_length=512,
            n_mels=128,
            f_min=0,
            f_max=11025,
        ),
        T.AmplitudeToDB(),
        T.FrequencyMasking(freq_mask_param=30),
        T.TimeMasking(time_mask_param=80),
    )

    val_transform = nn.Sequential(
        T.MelSpectrogram(
            sample_rate=22050,
            n_fft=1024,
            hop_length=512,
            n_mels=128,
            f_min=0,
            f_max=11025,
        ),
        T.AmplitudeToDB(),
    )

    metadata_file = data_dir / "meta" / "esc50.csv"
    train_dataset = ESC50Dataset(
        data_dir=data_dir,
        metadata_file=metadata_file,
        split="train",
        transform=train_transform,
        max_samples=max_train_samples,
    )
    val_dataset = ESC50Dataset(
        data_dir=data_dir,
        metadata_file=metadata_file,
        split="test",
        transform=val_transform,
        max_samples=max_val_samples,
    )

    print(f"Training samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    device = resolve_device(device_name)
    print(f"Using device: {device}")

    model = AudioCNN(num_classes=len(train_dataset.classes))
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    scheduler = OneCycleLR(
        optimizer,
        max_lr=max_lr,
        epochs=num_epochs,
        steps_per_epoch=len(train_dataloader),
        pct_start=0.1,
    )

    best_accuracy = -1.0
    checkpoint_path = output_dir / "best_model.pth"

    print("Starting training")
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0

        progress_bar = tqdm(
            train_dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}"
        )
        for data, target in progress_bar:
            data, target = data.to(device), target.to(device)

            if np.random.random() > 0.7:
                data, target_a, target_b, lam = mixup_data(data, target)
                output = model(data)
                loss = mixup_criterion(criterion, output, target_a, target_b, lam)
            else:
                output = model(data)
                loss = criterion(output, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            progress_bar.set_postfix({"Loss": f"{loss.item():.4f}"})

        avg_epoch_loss = epoch_loss / len(train_dataloader)
        writer.add_scalar("Loss/Train", avg_epoch_loss, epoch)
        writer.add_scalar(
            "Learning_Rate", optimizer.param_groups[0]["lr"], epoch
        )

        # Validation after each epoch
        model.eval()
        correct = 0
        total = 0
        val_loss = 0.0

        with torch.no_grad():
            for data, target in test_dataloader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                loss = criterion(outputs, target)
                val_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

        accuracy = 100.0 * correct / total
        avg_val_loss = val_loss / len(test_dataloader)

        writer.add_scalar("Loss/Validation", avg_val_loss, epoch)
        writer.add_scalar("Accuracy/Validation", accuracy, epoch)

        print(
            f"Epoch {epoch + 1} Loss: {avg_epoch_loss:.4f}, "
            f"Val Loss: {avg_val_loss:.4f}, Accuracy: {accuracy:.2f}%"
        )

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "accuracy": float(accuracy),
                    "epoch": int(epoch),
                    "classes": list(train_dataset.classes),
                },
                checkpoint_path,
            )
            print(f"New best model saved to {checkpoint_path}: {accuracy:.2f}%")

    writer.close()
    print(f"Training completed! Best accuracy: {best_accuracy:.2f}%")


def parse_args():
    parser = argparse.ArgumentParser(description="Train AudioCNN locally on ESC-50.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("ESC-50"),
        help="Path to the ESC-50 dataset directory (default: ESC-50).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models"),
        help="Directory for checkpoints and TensorBoard logs (default: models).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs (default: 100).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Training and validation batch size (default: 32).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.0005,
        help="Base learning rate for AdamW (default: 0.0005).",
    )
    parser.add_argument(
        "--max-lr",
        type=float,
        default=0.002,
        help="Maximum learning rate for OneCycleLR (default: 0.002).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to train on: auto, cpu, cuda, or mps (default: auto).",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Optional limit on training samples for quick smoke tests.",
    )
    parser.add_argument(
        "--max-val-samples",
        type=int,
        default=None,
        help="Optional limit on validation samples for quick smoke tests.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_lr=args.max_lr,
        device_name=args.device,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )
