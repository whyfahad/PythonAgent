#!/usr/bin/env python3
# train_graph_gnn.py — Train the hetero GNN on LogiQA graphs (raw text -> graph)

import os
import re
import json
import argparse
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader as HeteroLoader

from sentence_transformers import SentenceTransformer
from gnn_model import GraphQAGNN

# reproducibility (best-effort)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# ------------------------------
# Text utils
# ------------------------------
_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"“(])')
_WORD = re.compile(r"[a-zA-Z0-9']+")

def sent_split(passage: str, limit: int) -> List[str]:
    if not passage:
        return []
    try:
        sents = [s.strip() for s in _SENT_SPLIT.split(passage.strip()) if len(s.strip()) > 2]
        return sents[:limit]
    except Exception:
        return [passage.strip()][:limit]

def bag(s: str) -> set:
    return set(w.lower() for w in _WORD.findall(s or ""))

def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / max(1, union)

def letter_to_idx(x) -> int:
    if isinstance(x, int):
        return int(x)
    if isinstance(x, str) and x:
        c = x.strip().upper()[0]
        return {"A":0, "B":1, "C":2, "D":3}.get(c, 0)
    return 0

# ------------------------------
# IO
# ------------------------------
def read_jsonl(path: str) -> List[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out

# ------------------------------
# Graph building from raw LogiQA item
# ------------------------------
def extract_fields(item: dict) -> Tuple[str, str, List[str], int]:
    passage = item.get("passage") or item.get("context") or item.get("raw_passage") or ""
    question = item.get("question", "")
    options = item.get("options")
    if not options:
        # handle dict form
        options = [item.get("A",""), item.get("B",""), item.get("C",""), item.get("D","")]
    # label / answer
    label = item.get("label", item.get("answer", item.get("gold")))
    y = letter_to_idx(label)
    return passage, question, [str(o or "") for o in options[:4]], y

def embed_texts(model: SentenceTransformer, texts: List[str], device_embed: str = "cpu") -> torch.Tensor:
    # Always return CPU float32 tensor; DataLoader will move to GPU later
    with torch.no_grad():
        emb = model.encode(
            texts,
            convert_to_tensor=True,
            device=device_embed,
            show_progress_bar=False,
            normalize_embeddings=False,
        )
    # OPTIONAL: L2-normalize features (can help training stability)
    emb = F.normalize(emb, p=2, dim=-1)
    return emb.detach().to("cpu", dtype=torch.float32)

def build_graph_from_item(
    item: dict,
    model: SentenceTransformer,
    max_sents: int,
    min_overlap: float,
    qo_all_connect: bool = True,
    embed_device: str = "cpu"
) -> HeteroData:
    passage, question, options, y = extract_fields(item)

    # nodes: p (premise sentences), q (single question node), o (4 options)
    p_sents = sent_split(passage, max_sents)
    if not p_sents:
        p_sents = ["."]
    p_bags = [bag(s) for s in p_sents]

    o_texts = options if options else ["A","B","C","D"]
    o_bags = [bag(o) for o in o_texts]
    if len(o_texts) < 4:
        # pad to 4 options if needed
        while len(o_texts) < 4:
            o_texts.append(f"Option{len(o_texts)}")
            o_bags.append(set())

    # embeddings (kept on CPU; moved to GPU in the training loop)
    p_x = embed_texts(model, p_sents, device_embed=embed_device)             # [Np, D]
    q_x = embed_texts(model, [question if question else "?"], embed_device) # [1,  D]
    o_x = embed_texts(model, o_texts[:4], device_embed=embed_device)        # [4,  D]

    data = HeteroData()
    data["p"].x = p_x                      # [Np,D]
    data["q"].x = q_x                      # [1,D]
    data["o"].x = o_x                      # [4,D]
    data.y = torch.tensor([y], dtype=torch.long)  # gold index per-graph

    # (p) -MENTIONS-> (o) if lexical overlap >= min_overlap
    src_po, dst_po = [], []
    for i, pb in enumerate(p_bags):
        for j, ob in enumerate(o_bags[:4]):
            if jaccard(pb, ob) >= min_overlap:
                src_po.append(i)
                dst_po.append(j)
    if len(src_po) == 0:
        # ensure graph is connected: link each option to its best-overlap sentence
        for j, ob in enumerate(o_bags[:4]):
            best_i, best_sc = 0, -1.0
            for i, pb in enumerate(p_bags):
                sc = jaccard(pb, ob)
                if sc > best_sc:
                    best_sc, best_i = sc, i
            src_po.append(best_i)
            dst_po.append(j)
    data[("p","MENTIONS","o")].edge_index = torch.tensor([src_po, dst_po], dtype=torch.long)

    # (q) -> (o): connect to all options (lets the model learn alignment)
    if qo_all_connect:
        src_qo = [0, 0, 0, 0]
        dst_qo = [0, 1, 2, 3]
        data[("q","QO","o")].edge_index = torch.tensor([src_qo, dst_qo], dtype=torch.long)

    # (q) <-> (p): bidirectional to avoid "q not updated" warning and pass info
    src_qp = [0] * p_x.size(0)
    dst_qp = list(range(p_x.size(0)))
    data[("q","Q2P","p")].edge_index = torch.tensor([src_qp, dst_qp], dtype=torch.long)

    src_pq = list(range(p_x.size(0)))
    dst_pq = [0] * p_x.size(0)
    data[("p","P2Q","q")].edge_index = torch.tensor([src_pq, dst_pq], dtype=torch.long)

    return data

def build_graphs_from_jsonl(
    path: str,
    model: SentenceTransformer,
    max_sents: int,
    min_overlap: float,
    embed_device: str
) -> List[HeteroData]:
    raw = read_jsonl(path)
    graphs = []
    for it in raw:
        try:
            g = build_graph_from_item(
                it, model,
                max_sents=max_sents,
                min_overlap=min_overlap,
                qo_all_connect=True,
                embed_device=embed_device
            )
            graphs.append(g)
        except Exception:
            # skip malformed items
            pass
    return graphs

# ------------------------------
# Train / Eval
# ------------------------------
def evaluate(model: GraphQAGNN, loader: HeteroLoader, device: torch.device):
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    crit = nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device, non_blocking=(device.type == "cuda"))

            # Build inputs expected by GraphQAGNN
            x_dict = {k: batch[k].x for k in batch.node_types if hasattr(batch[k], "x")}
            edge_index_dict = {k: batch[k].edge_index for k in batch.edge_types if hasattr(batch[k], "edge_index")}

            probs, logits = model(x_dict, edge_index_dict)  # logits: [B, 4]
            if logits.dim() == 1:
                logits = logits.view(1, -1)  # safety

            y = batch.y.view(-1).to(device)               # [B]
            loss = crit(logits, y)
            loss_sum += float(loss.item()) * y.size(0)
            total += y.size(0)

            pred = logits.argmax(dim=-1)
            correct += int((pred == y).sum().item())

    acc = correct / max(1, total)
    avg_loss = loss_sum / max(1, total)
    return acc, avg_loss

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    crit = nn.CrossEntropyLoss()
    total = 0
    loss_sum = 0.0
    correct = 0

    for batch in loader:
        batch = batch.to(device, non_blocking=(device.type == "cuda"))
        x_dict = {k: batch[k].x for k in batch.node_types if hasattr(batch[k], "x")}
        edge_index_dict = {k: batch[k].edge_index for k in batch.edge_types if hasattr(batch[k], "edge_index")}
        y = batch.y.view(-1).to(device)

        optimizer.zero_grad(set_to_none=True)
        probs, logits = model(x_dict, edge_index_dict)    # logits: [B, 4]
        if logits.dim() == 1:
            logits = logits.view(1, -1)                   # safety
        loss = crit(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        loss_sum += float(loss.item()) * y.size(0)
        total += y.size(0)
        pred = logits.argmax(dim=-1)
        correct += int((pred == y).sum().item())

    acc = correct / max(1, total)
    avg_loss = loss_sum / max(1, total)
    return acc, avg_loss

# ------------------------------
# Args / Main
# ------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=str, required=True)
    p.add_argument("--dev", type=str, required=True)
    p.add_argument("--save", type=str, required=True)

    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--hid", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)

    # text embedding model & device (encode on CPU by default to avoid device mix)
    default_text_model = os.getenv("TEXT_EMB_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--text_model", type=str, default=default_text_model)
    p.add_argument("--embed_device", type=str, default="cpu", help="cpu or cuda")

    # graph construction
    p.add_argument("--max_sents", type=int, default=int(os.getenv("GNN_MAX_SENTS", "12")))
    p.add_argument("--min_overlap", type=float, default=float(os.getenv("GNN_MIN_OVERLAP", "0.07")))

    # training device
    default_dev = "cuda" if torch.cuda.is_available() else "cpu"
    p.add_argument("--device", type=str, default=default_dev)

    # quick sanity option (overfit a little subset)
    p.add_argument("--limit_train", type=int, default=0)
    p.add_argument("--limit_dev", type=int, default=0)

    return p.parse_args()

def infer_in_dim(sample: HeteroData) -> int:
    # Prefer option dim, else premise, else question
    for nt in ("o", "p", "q"):
        if nt in sample.node_types and hasattr(sample[nt], "x"):
            return int(sample[nt].x.size(-1))
    # fallback to any
    for nt in sample.node_types:
        if hasattr(sample[nt], "x"):
            return int(sample[nt].x.size(-1))
    raise RuntimeError("Cannot infer input dim: no node features found.")

def main():
    args = parse_args()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[Trainer] Device: {device}")
    print(f"[Trainer] Text model: {args.text_model} (embed on {args.embed_device})")

    # Load text encoder (kept on CPU by default)
    text_model = SentenceTransformer(
        args.text_model,
        device=(args.embed_device if args.embed_device in {"cuda","cpu"} else "cpu"),
    )

    # Build graphs from raw JSONL
    train_graphs = build_graphs_from_jsonl(args.train, text_model, args.max_sents, args.min_overlap, args.embed_device)
    dev_graphs   = build_graphs_from_jsonl(args.dev,   text_model, args.max_sents, args.min_overlap, args.embed_device)

    assert len(train_graphs) > 0, "No training graphs built."
    assert len(dev_graphs) > 0, "No dev graphs built."

    if args.limit_train > 0:
        train_graphs = train_graphs[:args.limit_train]
    if args.limit_dev > 0:
        dev_graphs = dev_graphs[:args.limit_dev]

    train_loader = HeteroLoader(train_graphs, batch_size=args.batch_size, shuffle=True,  num_workers=0)
    dev_loader   = HeteroLoader(dev_graphs,   batch_size=args.batch_size, shuffle=False, num_workers=0)

    in_dim = infer_in_dim(train_graphs[0])
    print(f"[Trainer] Inferred input dim: {in_dim}")

    model = GraphQAGNN(
        in_dim=in_dim,
        hid=args.hid,
        layers=args.layers,
        heads=args.heads,
        dropout=args.dropout,
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_dev = 0.0
    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        tr_acc, tr_loss = train_one_epoch(model, train_loader, optimizer, device)
        dv_acc, dv_loss = evaluate(model, dev_loader, device)
        print(f"[Epoch {epoch:02d}] "
              f"train_acc={tr_acc:.3f} train_loss={tr_loss:.4f} | "
              f"dev_acc={dv_acc:.3f} dev_loss={dv_loss:.4f}")

        if dv_acc >= best_dev:
            best_dev = dv_acc
            ckpt = {
                "state_dict": model.state_dict(),
                "in_dim": in_dim,
                "hid": args.hid,
                "layers": args.layers,
                "heads": args.heads,
                "dropout": args.dropout,
            }
            torch.save(ckpt, args.save)
            print(f"[Checkpoint] Saved to {args.save} (dev_acc={dv_acc:.3f})")

    print(f"[Done] Best dev_acc={best_dev:.3f}")

if __name__ == "__main__":
    main()
