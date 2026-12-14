"""Train the full detector on an image,label manifest with YOLO-format labels."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from yolov1_scratch_dataset import YOLODataset
from yolov1_scratch_loss import YoloLoss
from yolov1_scratch_model import YOLOv1GoogLeNet


def parse_args():
    voc = Path("data/VOCdevkit/VOC2007")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--images", type=Path, default=voc / "JPEGImages")
    parser.add_argument("--labels", type=Path, default=voc / "labels")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-steps", type=int, help="Limit total optimizer steps across epochs")
    parser.add_argument("--output", type=Path, default=Path("yolov1_scratch_checkpoint.pth"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0 or (
        args.max_steps is not None and args.max_steps <= 0
    ):
        parser.error("epochs, batch size, learning rate and max steps must be positive")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    dataset = YOLODataset(args.csv, args.images, args.labels)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    model = YOLOv1GoogLeNet().to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = YoloLoss()
    steps = 0
    for epoch in range(args.epochs):
        total_loss, count = 0.0, 0
        model.train()
        for images, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            predictions = model(images.to(args.device))
            loss = criterion(predictions, targets.to(args.device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {steps + 1}")
            loss.backward()
            optimizer.step()
            steps += 1
            total_loss += loss.item()
            count += images.shape[0]
            if steps == args.max_steps:
                break

        print(f"Epoch {epoch + 1}: {steps} total steps, loss/image={total_loss / count:.4f}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": model.state_dict(), "steps": steps}, args.output)
        if steps == args.max_steps:
            break


if __name__ == "__main__":
    main()
