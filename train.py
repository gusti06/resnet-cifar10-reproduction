import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models import plainnet, resnet


PAPER_ERRORS = {20: 8.75, 32: 7.51, 44: 7.17, 56: 6.97, 110: 6.43}
BATCH_SIZE = 128


def parse_args():
    parser = argparse.ArgumentParser(description="Train a CIFAR-10 ResNet or plain network.")
    parser.add_argument("--depth", type=int, default=20, help="network depth (6n+2)")
    parser.add_argument("--plain", action="store_true", help="disable residual shortcuts")
    parser.add_argument("--no-aug", action="store_true", help="disable data augmentation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iters", type=int, default=64000, help="total training iterations")
    parser.add_argument("--out", type=Path, default=Path("results/"), help="output directory")
    parser.add_argument("--amp", action="store_true", help="use mixed precision on CUDA")
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_pixel_mean(dataset):
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)
    pixel_sum = torch.zeros(3, 32, 32)
    count = 0
    for images, _ in loader:
        pixel_sum += images.sum(dim=0)
        count += images.size(0)
    return pixel_sum / count


def make_loaders(mean, no_aug, device):
    normalize = transforms.Normalize(mean=mean, std=torch.ones_like(mean))
    train_transforms = []
    if not no_aug:
        train_transforms.extend(
            [transforms.Pad(4), transforms.RandomCrop(32), transforms.RandomHorizontalFlip()]
        )
    train_transforms.extend([transforms.ToTensor(), normalize])
    train_dataset = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transforms.Compose(train_transforms)
    )
    test_dataset = datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=transforms.Compose([transforms.ToTensor(), normalize]),
    )
    loader_options = {
        "batch_size": BATCH_SIZE,
        "num_workers": 2,
        "pin_memory": device.type == "cuda",
    }
    return (
        DataLoader(train_dataset, shuffle=True, **loader_options),
        DataLoader(test_dataset, shuffle=False, **loader_options),
    )


def learning_rate(iteration, warmed_up, depth):
    base_lr = 0.1
    if depth >= 110 and not warmed_up:
        base_lr = 0.01
    if iteration >= 48000:
        return base_lr * 0.01
    if iteration >= 32000:
        return base_lr * 0.1
    return base_lr


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = 0.0
    correct = 0
    count = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss_sum += criterion(logits, labels).item()
            correct += logits.argmax(dim=1).eq(labels).sum().item()
            count += labels.size(0)
    return loss_sum / count, 100.0 * (count - correct) / count


def save_curves(log_path, output_path):
    history = pd.read_csv(log_path)
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="Train")
    axes[0].plot(history["epoch"], history["test_loss"], label="Test")
    axes[0].set_title("Loss")
    axes[1].plot(history["epoch"], history["train_err"], label="Train")
    axes[1].plot(history["epoch"], history["test_err"], label="Test")
    axes[1].set_title("Error (%)")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def main():
    args = parse_args()
    if args.iters < 0:
        raise ValueError("--iters must be non-negative")
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda"
    if args.amp and not use_amp:
        print("CUDA is unavailable; continuing without mixed precision.")

    model = (plainnet if args.plain else resnet)(args.depth).to(device)
    raw_train = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transforms.ToTensor()
    )
    mean = compute_pixel_mean(raw_train)
    train_loader, test_loader = make_loaders(mean, args.no_aug, device)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "log.csv"
    checkpoint_path = args.out / "last.pt"
    start_epoch = 0
    global_step = 0
    warmed_up = args.depth < 110
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint.get("scaler", {}))
        start_epoch = checkpoint["epoch"]
        global_step = checkpoint["iter"]
        warmed_up = checkpoint.get("warmed_up", warmed_up)
        print(f"Resuming from iteration {global_step}.")

    if not log_path.exists():
        with log_path.open("w", newline="") as log_file:
            csv.writer(log_file).writerow(
                ["epoch", "iter", "lr", "train_loss", "train_err", "test_loss", "test_err", "epoch_time_s"]
            )

    epoch = start_epoch
    while global_step < args.iters:
        model.train()
        start_time = time.time()
        loss_sum = 0.0
        correct = 0
        seen = 0
        last_lr = learning_rate(global_step, warmed_up, args.depth)
        for images, labels in train_loader:
            if global_step >= args.iters:
                break
            last_lr = learning_rate(global_step, warmed_up, args.depth)
            for group in optimizer.param_groups:
                group["lr"] = last_lr
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels) / labels.size(0)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_size = labels.size(0)
            loss_sum += loss.item() * batch_size
            correct += logits.detach().argmax(dim=1).eq(labels).sum().item()
            seen += batch_size
            global_step += 1
            if args.depth >= 110 and not warmed_up and (seen - correct) / seen < 0.8:
                warmed_up = True

        train_loss = loss_sum / seen
        train_err = 100.0 * (seen - correct) / seen
        test_loss, test_err = evaluate(model, test_loader, criterion, device)
        epoch_time = time.time() - start_time
        with log_path.open("a", newline="") as log_file:
            csv.writer(log_file).writerow(
                [
                    epoch + 1,
                    global_step,
                    last_lr,
                    train_loss,
                    train_err,
                    test_loss,
                    test_err,
                    epoch_time,
                ]
            )
        torch.save(
            {
                "epoch": epoch + 1,
                "iter": global_step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "warmed_up": warmed_up,
            },
            checkpoint_path,
        )
        print(
            f"Epoch {epoch + 1}: iter={global_step} lr={last_lr:g} "
            f"train_err={train_err:.2f}% test_err={test_err:.2f}%"
        )
        epoch += 1

    final_test_loss, final_test_err = evaluate(model, test_loader, criterion, device)
    config = vars(args)
    config.update(
        {
            "out": str(args.out),
            "device": str(device),
            "mixed_precision": use_amp,
            "final_test_loss": final_test_loss,
            "final_test_error": final_test_err,
            "final_test_accuracy": 100.0 - final_test_err,
        }
    )
    with (args.out / "config.json").open("w") as config_file:
        json.dump(config, config_file, indent=2)
    if log_path.stat().st_size > 0:
        save_curves(log_path, args.out / "curve.png")

    if args.depth in PAPER_ERRORS:
        paper_error = PAPER_ERRORS[args.depth]
        our_accuracy = 100.0 - final_test_err
        paper_accuracy = 100.0 - paper_error
        print(
            f"Final test error: {final_test_err:.2f}% "
            f"(paper Table 6: {paper_error:.2f}%). "
            f"Achievement: {our_accuracy / paper_accuracy * 100:.2f}%."
        )
    else:
        print(f"Final test error: {final_test_err:.2f}%.")


if __name__ == "__main__":
    main()
