"""002 — Minimal CNN on MNIST (single file)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CKPT = ROOT / "checkpoints" / "cnn_mnist.pt"


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.drop = nn.Dropout(0.25)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # 14x14
        x = self.pool(F.relu(self.conv2(x)))  # 7x7
        x = x.flatten(1)
        x = self.drop(F.relu(self.fc1(x)))
        return self.fc2(x)


def get_loaders(batch: int):
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    DATA.mkdir(parents=True, exist_ok=True)
    train_ds = datasets.MNIST(DATA, train=True, download=True, transform=tfm)
    test_ds = datasets.MNIST(DATA, train=False, download=True, transform=tfm)
    kw = dict(batch_size=batch, num_workers=0, pin_memory=torch.cuda.is_available())
    return (
        DataLoader(train_ds, shuffle=True, **kw),
        DataLoader(test_ds, shuffle=False, **kw),
    )


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    ok = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        ok += (pred == y).sum().item()
        n += y.size(0)
    return 100.0 * ok / n


def cmd_env(_):
    print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
    try:
        import torchvision as tv

        print("torchvision", tv.__version__)
    except ImportError:
        raise SystemExit("need torchvision: uv sync (in 002/)")
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0))
        free, total = torch.cuda.mem_get_info()
        print(f"vram {free/1024**3:.1f}G free / {total/1024**3:.1f}G")
        x = torch.randn(8, 1, 28, 28, device="cuda")
        print("cnn smoke", CNN().cuda()(x).shape)


def cmd_train(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device)
    train_loader, test_loader = get_loaders(a.batch)
    model = CNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    t0 = time.time()
    step = 0
    model.train()
    for epoch in range(1, a.epochs + 1):
        total_loss, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * y.size(0)
            n += y.size(0)
            step += 1
            if step % 100 == 0:
                print(f"epoch {epoch} step {step} loss={loss.item():.3f}", flush=True)
        train_acc = accuracy(model, train_loader, device)
        test_acc = accuracy(model, test_loader, device)
        print(
            f"epoch {epoch}/{a.epochs}  loss={total_loss/n:.3f}  "
            f"train_acc={train_acc:.1f}%  test_acc={test_acc:.1f}%  "
            f"{time.time()-t0:.0f}s",
            flush=True,
        )

    CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "test_acc": test_acc}, CKPT)
    print(f"saved {CKPT}  test_acc={test_acc:.1f}%")


def cmd_predict(a):
    if not CKPT.exists():
        raise SystemExit(f"no checkpoint: {CKPT}\nrun: python main.py 002 train")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    model = CNN().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    _, test_loader = get_loaders(a.batch)
    # one batch of samples
    x, y = next(iter(test_loader))
    x, y = x[: a.n].to(device), y[: a.n]
    with torch.no_grad():
        pred = model(x).argmax(1).cpu()
    print(f"checkpoint test_acc={ckpt.get('test_acc', '?')}")
    print("idx  true  pred  ok")
    for i in range(a.n):
        t, p = int(y[i]), int(pred[i])
        print(f"{i:3d}  {t:4d}  {p:4d}  {'Y' if t == p else 'N'}")
    print(f"batch acc={(pred == y.cpu()).float().mean()*100:.1f}%")


def main():
    p = argparse.ArgumentParser(description="002 CNN MNIST")
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("env", help="check CUDA + CNN smoke")
    pe.set_defaults(func=cmd_env)

    pt = sub.add_parser("train", help="train CNN on MNIST")
    pt.add_argument("--epochs", type=int, default=3)
    pt.add_argument("--batch", type=int, default=128)
    pt.add_argument("--lr", type=float, default=1e-3)
    pt.set_defaults(func=cmd_train)

    pp = sub.add_parser("predict", help="run a few test predictions")
    pp.add_argument("-n", type=int, default=20, help="num samples")
    pp.add_argument("--batch", type=int, default=128)
    pp.set_defaults(func=cmd_predict)

    # alias gen -> predict (same CLI style as 001)
    pg = sub.add_parser("gen", help="alias of predict")
    pg.add_argument("-n", type=int, default=20)
    pg.add_argument("--batch", type=int, default=128)
    pg.set_defaults(func=cmd_predict)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
