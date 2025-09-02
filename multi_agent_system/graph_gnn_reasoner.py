#!/usr/bin/env python3
# graph_gnn_reasoner.py — Hybrid graph reasoner:
#  - Builds a hetero graph for a trained GNN (if available)
#  - Adds lexical Q/O heuristics (overlap, negation, implications, exclusivity)
#  - Uses concept_extracted to bias evidence when concepts align
#  - Publishes option priors + support_chains → "graph_reasoned"
#
# Inputs:   user_input, concept_extracted
# Publishes: graph_reasoned
#
# Env vars:
# - REDIS_HOST, REDIS_PORT
# - GNN_CKPT=./checkpoints/graph_qa_gnn.pt
# - TEXT_EMB_MODEL=sentence-transformers/all-MiniLM-L6-v2
# - EMBED_DEVICE=cpu|cuda       (embeddings device; model runs on CUDA if available)
# - GNN_MAX_SENTS=12
# - GNN_MIN_OVERLAP=0.07
# - GNN_TOPK_SUPPORT=3          (# sentences to keep per option)
# - HYB_GNN=0.7                 (weight on GNN logits)
# - HYB_HEUR=0.3                (weight on heuristic logits)
# - HYB_QO=0.2                  (extra Q↔O similarity weight added to each option)
# - TEMP=0.6                    (softmax temperature for final probs)
# - QS_W=0.6                    (question↔sentence bonus when sentence supports option)
# - MENTIONS_W=1.0              (sentence↔option overlap weight)
# - CN_W=0.6                    (concept cue bonus)
# - IMPLIES_W=0.25              (if/then style bonus)
# - NEG_PENAL=1.0               (negation XOR penalty)
# - EXCL_PENAL=0.4              (mutual exclusivity penalty per overlapping-evidence hit)
# - MIN_OVERLAP=0.07            (same as GNN_MIN_OVERLAP; heuristics gate)
# - QUOTE_SENT_LIMIT=8          (how many passage sentences to echo back for LLM evidence)
#
# Robust fallbacks:
# - If checkpoint missing or model forward fails, we degrade to pure heuristics.
# - If embeddings fail, we still do token-overlap heuristics.

import os, re, json, time, math
import torch
import torch.nn.functional as F
from typing import List, Dict, Tuple
from torch_geometric.data import HeteroData
import redis

# Optional heavy deps
try:
    from sentence_transformers import SentenceTransformer
    _SENT_OK = True
except Exception:
    SentenceTransformer = None
    _SENT_OK = False

try:
    from gnn_model import GraphQAGNN
    _GNN_OK = True
except Exception:
    GraphQAGNN = None
    _GNN_OK = False

# ---------------- CFG / ENV ----------------
REDIS_HOST = os.getenv("REDIS_HOST","localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT","6379"))

PUBLISH_CH = "graph_reasoned"
SUB_CHANS  = ["user_input", "concept_extracted"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMBED_DEVICE = os.getenv("EMBED_DEVICE","cpu")

GNN_CKPT = os.getenv("GNN_CKPT", "./checkpoints/graph_qa_gnn.pt")
TEXT_EMB_MODEL = os.getenv("TEXT_EMB_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

MAX_SENTS   = int(os.getenv("GNN_MAX_SENTS", "12"))
MIN_OVERLAP = float(os.getenv("GNN_MIN_OVERLAP", os.getenv("MIN_OVERLAP","0.07")))
TOPK_SUPPORT = int(os.getenv("GNN_TOPK_SUPPORT", "3"))
QUOTE_SENT_LIMIT = int(os.getenv("QUOTE_SENT_LIMIT","8"))

# Hybrid weights
HYB_GNN  = float(os.getenv("HYB_GNN","0.7"))
HYB_HEUR = float(os.getenv("HYB_HEUR","0.3"))
HYB_QO   = float(os.getenv("HYB_QO","0.2"))
TEMP     = float(os.getenv("TEMP","0.6"))

# Heuristic tunables
QS_W       = float(os.getenv("QS_W","0.6"))
MENTIONS_W = float(os.getenv("MENTIONS_W","1.0"))
CN_W       = float(os.getenv("CN_W","0.6"))
IMPLIES_W  = float(os.getenv("IMPLIES_W","0.25"))
NEG_PENAL  = float(os.getenv("NEG_PENAL","1.0"))
EXCL_PENAL = float(os.getenv("EXCL_PENAL","0.4"))

# ---------------- text / regex utils ----------------
_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"“(])')
_WORD = re.compile(r"[a-zA-Z0-9']+")

STOPWORDS = {
    "the","a","an","and","or","but","if","then","than","to","of","in","on","for","with","as","by","at","from",
    "that","this","these","those","is","are","was","were","be","been","being","it","its","their","there","here",
    "which","who","whom","whose","into","over","under","such"
}
NEG = {
    "no","not","never","none","nobody","nothing","nowhere","neither","nor","without",
    "cannot","can't","won't","doesn't","isn't","aren't","wasn't","weren't","don't","didn't",
    "shouldn't","wouldn't","couldn't"
}
IMPLIES_CUES = {"if","then","implies","only if","therefore","hence","thus","so that","as a result","consequently"}

def sent_split(passage: str, limit: int) -> List[str]:
    if not passage: return []
    try:
        sents = [s.strip() for s in _SENT_SPLIT.split(passage.strip()) if len(s.strip()) > 3]
        return sents[:max(0,limit)]
    except Exception:
        return [passage.strip()][:max(0,limit)]

def bag(s: str) -> set:
    return set(t for t in (w.lower() for w in _WORD.findall(s or "")) if t not in STOPWORDS)

def jaccard(a: set, b: set) -> float:
    if not a or not b: return 0.0
    inter = len(a & b);  uni = len(a | b)
    return 0.0 if uni == 0 else inter/uni

def contains_neg(s: str) -> bool:
    toks = _WORD.findall((s or "").lower())
    return any(t in NEG for t in toks)

def normalize_options(opts) -> List[str]:
    if isinstance(opts, dict):
        lst = [opts.get("A",""), opts.get("B",""), opts.get("C",""), opts.get("D","")]
    else:
        lst = (opts or [])[:4]
        while len(lst) < 4: lst.append("")
    clean = []
    for i, x in enumerate(lst[:4]):
        s = str(x or "")
        m = re.match(r"^\s*[A-D]\.\s*(.*)$", s)
        clean.append((m.group(1) if m else s).strip())
    return clean

# ------------- concept surfaces cache -------------
concept_cache: Dict[str, set] = {}  # id -> set(tokens)
def _cache_concepts(msg: dict):
    sid = str(msg.get("id","") or "")
    if not sid: return
    conc = set()
    for c in (msg.get("concepts") or []):
        text = (c.get("concept") if isinstance(c, dict) else str(c)) or ""
        for w in bag(text):
            if len(w) >= 3: conc.add(w)
    if conc:
        concept_cache[sid] = conc

# ---------------- GNN graph build ----------------
def build_runtime_graph(item, encoder: SentenceTransformer, max_sents: int, min_overlap: float,
                        embed_device: str = "cpu") -> Tuple[HeteroData, List[str], torch.Tensor, torch.Tensor, torch.Tensor]:
    passage = item.get("passage") or item.get("context") or item.get("raw_passage") or ""
    question = item.get("question","") or "?"
    options  = normalize_options(item.get("options"))

    p_sents = sent_split(passage, max_sents)
    if not p_sents: p_sents = ["."]
    with torch.no_grad():
        px = encoder.encode(p_sents, convert_to_tensor=True, device=embed_device, show_progress_bar=False).detach().to("cpu", dtype=torch.float32)
        qx = encoder.encode([question], convert_to_tensor=True, device=embed_device, show_progress_bar=False).detach().to("cpu", dtype=torch.float32)
        ox = encoder.encode(options if options else ["A","B","C","D"], convert_to_tensor=True, device=embed_device, show_progress_bar=False).detach().to("cpu", dtype=torch.float32)

    data = HeteroData()
    data["p"].x = px
    data["q"].x = qx
    data["o"].x = ox

    # (p) -MENTIONS-> (o): jaccard overlap links (built later in heuristics; edges not required by all GNNs)
    # Keep at least one link per option (use best sentence)
    p_bags  = [bag(s) for s in p_sents]
    o_bags  = [bag(o) for o in options]
    src_po, dst_po = [], []
    for i, pb in enumerate(p_bags):
        for j, ob in enumerate(o_bags):
            if jaccard(pb, ob) >= min_overlap:
                src_po.append(i); dst_po.append(j)
    if not src_po:
        for j, ob in enumerate(o_bags):
            best_i, best_sc = 0, -1.0
            for i, pb in enumerate(p_bags):
                sc = jaccard(pb, ob)
                if sc > best_sc: best_i, best_sc = i, sc
            src_po.append(best_i); dst_po.append(j)
    data[("p","MENTIONS","o")].edge_index = torch.tensor([src_po, dst_po], dtype=torch.long)

    # (q) -> (o) dense
    data[("q","QO","o")].edge_index = torch.tensor([[0,0,0,0],[0,1,2,3]], dtype=torch.long)
    # (q) <-> (p)
    data[("q","Q2P","p")].edge_index = torch.tensor([[0]*px.size(0), list(range(px.size(0)))], dtype=torch.long)
    data[("p","P2Q","q")].edge_index = torch.tensor([list(range(px.size(0))), [0]*px.size(0)], dtype=torch.long)

    return data, p_sents, qx, ox, px

def _softmax_list(xs: List[float], temp: float) -> List[float]:
    if not xs: return []
    m = max(xs)
    exps = [math.exp((x - m)/max(1e-6,temp)) for x in xs]
    s = sum(exps) or 1.0
    return [v/s for v in exps]

def _cosine_batch(a: torch.Tensor, b: torch.Tensor) -> List[float]:
    # a: [1,d], b: [n,d]
    if a is None or b is None: return [0.0]* (b.size(0) if isinstance(b, torch.Tensor) else 4)
    a = a.to(torch.float32)
    b = b.to(torch.float32)
    a = a / (a.norm(dim=-1, keepdim=True) + 1e-8)
    b = b / (b.norm(dim=-1, keepdim=True) + 1e-8)
    sim = (a @ b.T).squeeze(0)  # [n]
    return [float(x) for x in sim]

# ---------------- Heuristic scorer ----------------
def heuristic_scores(item: dict, p_sents: List[str], q_text: str, options: List[str], sid_concepts: set) -> Tuple[Dict[str,float], Dict[str,List[dict]]]:
    letters = ["A","B","C","D"]
    q_bag = bag(q_text or "")
    o_bags = [bag(o) for o in options]
    meta = []
    for s in p_sents:
        sb = bag(s)
        meta.append({
            "text": s,
            "bag": sb,
            "neg": contains_neg(s),
            "implies": any(c in s.lower() for c in IMPLIES_CUES),
            "q_overlap": jaccard(sb, q_bag),
        })

    per_opt_contribs = {L: [] for L in letters}
    per_opt_ev       = {L: [] for L in letters}

    for j, L in enumerate(letters):
        ob = o_bags[j]
        opt_neg = any(t in NEG for t in ob)
        for m in meta:
            ov = jaccard(m["bag"], ob)
            if ov < MIN_OVERLAP:
                continue
            contrib = MENTIONS_W * ov
            ev_type = "MENTIONS"
            # concept cue (both sentence and option share a concept token)
            if sid_concepts and (m["bag"] & sid_concepts) and (ob & sid_concepts):
                contrib += CN_W
                ev_type = "CN_CUE" if contrib > MENTIONS_W*ov else ev_type
            if m["implies"]:
                contrib += IMPLIES_W
                if ev_type == "MENTIONS": ev_type = "IMPLIES"
            if m["neg"] ^ opt_neg:
                contrib -= NEG_PENAL * (0.5 + 0.5*ov)
                ev_type = "NEG-MISMATCH"
            if m["q_overlap"] > 0:
                contrib += QS_W * m["q_overlap"]

            per_opt_contribs[L].append((contrib, m["text"], ev_type))
            per_opt_ev[L].append({"prem": f"\"{m['text']}\"", "edge": ev_type, "score": contrib})

    # Top-K pooling
    logits = {}
    raw_evidence = {L: [] for L in letters}
    for L in letters:
        contribs = sorted(per_opt_contribs[L], key=lambda x: x[0], reverse=True)
        topk = contribs[:max(1, TOPK_SUPPORT)]
        logits[L] = sum(c for c, _, _ in topk)
        topset = set(t for _, t, _ in topk)
        raw_evidence[L] = [e for e in per_opt_ev[L] if e["prem"].strip('"') in topset]

    # Mutual exclusivity: penalize overlapping evidence sentences across options
    def _b(txt): return bag(txt)
    for L in letters:
        for M in letters:
            if L == M: continue
            overlap_hits = 0
            for e1 in raw_evidence[L]:
                for e2 in raw_evidence[M]:
                    t1 = e1["prem"].strip('"'); t2 = e2["prem"].strip('"')
                    if not t1 or not t2: continue
                    if jaccard(_b(t1), _b(t2)) >= 0.5:
                        overlap_hits += 1
            if overlap_hits:
                logits[L] -= EXCL_PENAL * overlap_hits

    # Trim evidence by priority
    priority = {"MENTIONS": 0, "CN_CUE": 1, "IMPLIES": 2, "NEG-MISMATCH": 3}
    trimmed = {}
    for L in letters:
        items = sorted(raw_evidence[L], key=lambda d: (priority.get(d.get("edge","MENTIONS"), 9), -d.get("score",0)))
        keep, seen = [], set()
        for it in items:
            prem = it.get("prem","")
            if prem in seen:
                continue
            keep.append({"prem": prem, "edge": it.get("edge","")})
            seen.add(prem)
            if len(keep) >= TOPK_SUPPORT: break
        trimmed[L] = keep

    return logits, trimmed

# ---------------- Main ----------------
def main():
    print(f"[GraphGNNReasoner] device={DEVICE.type} | ckpt={GNN_CKPT} | encoder={TEXT_EMB_MODEL} | hyb=(gnn={HYB_GNN}, heuristics={HYB_HEUR}, qo={HYB_QO})")
    r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

    enc = None
    if _SENT_OK:
        try:
            enc = SentenceTransformer(TEXT_EMB_MODEL, device=(EMBED_DEVICE if EMBED_DEVICE in {"cpu","cuda"} else "cpu"))
        except Exception as e:
            print("[GraphGNNReasoner] SentenceTransformer load failed; will run heuristics only:", e)

    model = None
    if _GNN_OK and os.path.isfile(GNN_CKPT) and enc is not None:
        try:
            ckpt = torch.load(GNN_CKPT, map_location="cpu")
            hid     = int(ckpt.get("hid", 256))
            layers  = int(ckpt.get("layers", 2))
            heads   = int(ckpt.get("heads", 2))
            dropout = float(ckpt.get("dropout", 0.1))
            in_dim  = enc.get_sentence_embedding_dimension() if enc else int(ckpt.get("in_dim", 384))
            model = GraphQAGNN(in_dim=in_dim, hid=hid, layers=layers, heads=heads, dropout=dropout)
            model.load_state_dict(ckpt["state_dict"], strict=False)
            model = model.to(DEVICE).eval()
            print("[GraphGNNReasoner] GNN loaded.")
        except Exception as e:
            print("[GraphGNNReasoner] GNN load failed; using heuristics only:", e)
            model = None
    else:
        if not os.path.isfile(GNN_CKPT):
            print("[GraphGNNReasoner] GNN checkpoint not found; heuristics only.")
        if enc is None:
            print("[GraphGNNReasoner] Encoder missing; severe fallback to lexical only.")

    pub = r.pubsub(ignore_subscribe_messages=True)
    pub.subscribe(*SUB_CHANS)
    print(f"[GraphGNNReasoner] subscribed: {SUB_CHANS}")

    for msg in pub.listen():
        ch = msg.get("channel"); data = msg.get("data")
        if isinstance(ch, bytes): ch = ch.decode()
        if isinstance(data, bytes): data = data.decode()

        # capture concepts
        if ch == "concept_extracted":
            try:
                payload = json.loads(data) if data and data.strip().startswith("{") else {}
            except Exception:
                payload = {}
            _cache_concepts(payload)
            continue

        if ch != "user_input":
            continue

        try:
            payload = json.loads(data) if data and data.strip().startswith("{") else {}
        except Exception:
            payload = {}

        qid = str(payload.get("id","") or "")
        if not qid:
            continue

        passage = payload.get("passage") or payload.get("context") or payload.get("raw_passage") or ""
        question = payload.get("question","") or "?"
        options_clean = normalize_options(payload.get("options"))
        p_sents = sent_split(passage, MAX_SENTS)

        # --- Heuristic pass (always available)
        sid_concepts = concept_cache.get(qid, set())
        heur_logits_map, support_chains = heuristic_scores(payload, p_sents, question, options_clean, sid_concepts)
        letters = ["A","B","C","D"]
        heur_logits = [float(heur_logits_map.get(L, 0.0)) for L in letters]

        # --- Q↔O cosine similarity (if encoder available)
        qo_sim = [0.0, 0.0, 0.0, 0.0]
        px = ox = qx = None

        if enc is not None:
            try:
                # Reuse build for embeddings and graph (but we won't error on failure)
                g, sent_texts, qx, ox, px = build_runtime_graph(payload, enc, MAX_SENTS, MIN_OVERLAP, embed_device=EMBED_DEVICE)
                p_sents = sent_texts  # ensure consistent tokenization
                qo_sim = _cosine_batch(qx, ox)
                # GNN forward
                gnn_logits = [0.0, 0.0, 0.0, 0.0]
                if model is not None:
                    with torch.no_grad():
                        x_dict = {nt: g[nt].x.to(DEVICE) for nt in g.node_types if hasattr(g[nt], "x")}
                        edge_index_dict = {et: g[et].edge_index.to(DEVICE) for et in g.edge_types if hasattr(g[et], "edge_index")}
                        out = model(x_dict, edge_index_dict)
                        # Support both (probs, logits) or just logits
                        if isinstance(out, tuple) and len(out) == 2:
                            _, logits = out
                        else:
                            logits = out
                        logits = logits.view(-1).to("cpu")
                        gnn_logits = [float(x) for x in logits[:4]]
                else:
                    gnn_logits = [0.0,0.0,0.0,0.0]
            except Exception as e:
                print("[GraphGNNReasoner] Graph/forward failed; falling back to heuristics only:", e)
                gnn_logits = [0.0,0.0,0.0,0.0]
        else:
            gnn_logits = [0.0,0.0,0.0,0.0]

        # --- Hybrid combine ---
        # Scale components; qo_sim is added (not softmaxed), heuristics/gnn are logits-ish
        hyb_logits = []
        for i in range(4):
            v = HYB_GNN*gnn_logits[i] + HYB_HEUR*heur_logits[i] + HYB_QO*qo_sim[i]
            hyb_logits.append(v)

        # final softmax
        probs = _softmax_list(hyb_logits, max(1e-6, TEMP))
        option_scores = {letters[i]: float(probs[i]) for i in range(4)}

        out = {
            "id": qid,
            "option_scores": option_scores,
            "support_chains": support_chains,               # [{"prem":"\"...\"","edge":"TYPE"},...]
            "passage_sentences": p_sents[:QUOTE_SENT_LIMIT] # coordinator shows these to LLM
        }

        # Publish + cache
        try:
            r.publish(PUBLISH_CH, json.dumps(out, ensure_ascii=False))
            r.set(f"graph_reasoned:{qid}", json.dumps(out, ensure_ascii=False))
        except Exception as e:
            print("[GraphGNNReasoner] publish error:", e)

        print(f"[GraphGNNReasoner] id={qid} :: scores={option_scores}")

if __name__ == "__main__":
    main()
