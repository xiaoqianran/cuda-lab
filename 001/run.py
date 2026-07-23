"""Minimal char-level GPT: train / generate on CUDA. One file only."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "tinyshakespeare.txt"
CKPT = ROOT / "checkpoints" / "best.pt"
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

# --- model ---
class GPT(nn.Module):
    def __init__(self, vocab: int, block=256, n_layer=6, n_head=6, n_embd=384, drop=0.1):
        super().__init__()
        self.block = block
        self.tok = nn.Embedding(vocab, n_embd)
        self.pos = nn.Embedding(block, n_embd)
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, block, drop) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab, bias=False)
        self.tok.weight = self.head.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0, 0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.drop(self.tok(idx) + self.pos(torch.arange(T, device=idx.device)))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, n, temperature=0.8, top_k=40, stream=False):
        self.eval()
        for _ in range(n):
            x = idx[:, -self.block :]
            logits, _ = self(x)
            logits = logits[:, -1] / max(temperature, 1e-6)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            nxt = torch.multinomial(F.softmax(logits, -1), 1)
            idx = torch.cat([idx, nxt], 1)
            if stream:
                yield int(nxt.item())
        if not stream:
            yield idx


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block, drop):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)
        assert n_embd % n_head == 0
        self.nh, self.hd = n_head, n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.attn_drop = nn.Dropout(drop)
        self.resid_drop = nn.Dropout(drop)
        self.register_buffer("mask", torch.tril(torch.ones(block, block))[None, None], False)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd), nn.Dropout(drop)
        )

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(B, T, 3, self.nh, self.hd).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf")).softmax(-1)
        y = (self.attn_drop(att) @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.resid_drop(self.proj(y))
        return x + self.mlp(self.ln2(x))


# --- data helpers ---
def load_text() -> str:
    DATA.parent.mkdir(parents=True, exist_ok=True)
    if not DATA.exists() or DATA.stat().st_size == 0:
        print("downloading data...")
        urllib.request.urlretrieve(URL, DATA)
    return DATA.read_text(encoding="utf-8")


def batch(data, bs, block, device):
    i = torch.randint(len(data) - block - 1, (bs,))
    x = torch.stack([data[j : j + block] for j in i])
    y = torch.stack([data[j + 1 : j + 1 + block] for j in i])
    return x.to(device), y.to(device)


@torch.no_grad()
def eval_loss(model, data, bs, block, device, n=20):
    model.eval()
    losses = []
    for _ in range(n):
        x, y = batch(data, bs, block, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


# --- commands ---
def cmd_env(_):
    print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA")
    print("gpu", torch.cuda.get_device_name(0))
    free, total = torch.cuda.mem_get_info()
    print(f"vram {free/1024**3:.1f}G free / {total/1024**3:.1f}G")
    x = torch.randn(512, 512, device="cuda")
    print("matmul", (x @ x).shape)


def cmd_train(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    text = load_text()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train_d, val_d = data[:n], data[n:]
    print(f"chars={len(text)} vocab={len(chars)}")

    model = GPT(len(chars), a.block, a.n_layer, a.n_head, a.n_embd).to(device)
    print(f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    best, t0 = 1e9, time.time()
    model.train()

    for step in range(1, a.steps + 1):
        x, y = batch(train_d, a.batch, a.block, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 50 == 0 or step == 1:
            print(f"step {step}/{a.steps} loss={loss.item():.3f}  {time.time()-t0:.0f}s", flush=True)

        if step % a.eval_every == 0 or step == a.steps:
            tr = eval_loss(model, train_d, a.batch, a.block, device)
            va = eval_loss(model, val_d, a.batch, a.block, device)
            print(f"  eval train={tr:.3f} val={va:.3f}", flush=True)
            if va < best:
                best = va
                meta = {
                    "vocab_size": len(chars),
                    "stoi": stoi,
                    "itos": {str(k): v for k, v in itos.items()},
                    "block_size": a.block,
                    "n_layer": a.n_layer,
                    "n_head": a.n_head,
                    "n_embd": a.n_embd,
                    "step": step,
                    "val_loss": va,
                }
                torch.save({"model": model.state_dict(), "meta": meta}, CKPT)
                (CKPT.parent / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"  saved {CKPT} val={best:.3f}", flush=True)

    print(f"done {a.steps} steps in {(time.time()-t0)/60:.1f}m best_val={best:.3f}")


def cmd_gen(a):
    if not CKPT.exists():
        raise SystemExit(f"no checkpoint: {CKPT}\nrun: uv run python run.py train")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    m = ckpt["meta"]
    model = GPT(m["vocab_size"], m["block_size"], m["n_layer"], m["n_head"], m["n_embd"], drop=0.0)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    stoi, itos = m["stoi"], {int(k): v for k, v in m["itos"].items()}
    bad = [c for c in a.prompt if c not in stoi]
    if bad:
        raise SystemExit(f"unknown chars in prompt: {bad!r}")
    idx = torch.tensor([[stoi[c] for c in a.prompt]], device=device)
    sys.stdout.write(a.prompt)
    sys.stdout.flush()
    for tid in model.generate(idx, a.n, a.temperature, a.top_k, stream=True):
        sys.stdout.write(itos[tid])
        sys.stdout.flush()
    print()


def main():
    p = argparse.ArgumentParser(description="Minimal TinyGPT (one file)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("env", help="check CUDA")
    pe.set_defaults(func=cmd_env)

    pt = sub.add_parser("train", help="train model")
    pt.add_argument("--steps", type=int, default=3000)
    pt.add_argument("--batch", type=int, default=64)
    pt.add_argument("--block", type=int, default=256)
    pt.add_argument("--n-layer", type=int, default=6)
    pt.add_argument("--n-head", type=int, default=6)
    pt.add_argument("--n-embd", type=int, default=384)
    pt.add_argument("--lr", type=float, default=3e-4)
    pt.add_argument("--eval-every", type=int, default=250)
    pt.set_defaults(func=cmd_train)

    pg = sub.add_parser("gen", help="stream generate")
    pg.add_argument("--prompt", default="ROMEO:")
    pg.add_argument("-n", type=int, default=400, help="new chars")
    pg.add_argument("--temperature", type=float, default=0.8)
    pg.add_argument("--top-k", type=int, default=40)
    pg.set_defaults(func=cmd_gen)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
