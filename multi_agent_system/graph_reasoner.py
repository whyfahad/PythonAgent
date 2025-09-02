#!/usr/bin/env python3
# graph_reasoner.py — lightweight graph-based reasoning
# v2.4 (accuracy-focused): IDF-weighted overlaps + phrase + numbers + exclusivity polish + AOA/NOTA handling
#
# Listens:   user_input, concept_extracted
# Publishes: graph_reasoned
#
# Env vars (optional):
# - REDIS_HOST, REDIS_PORT
# - GRAPH_SENT_LIMIT=12
# - GRAPH_EVIDENCE_CAP=3
# - GRAPH_TOPK=3                 (how many sentences to pool per option)
# - GRAPH_TEMP=0.5
# - GRAPH_QO_W=1.2               (question→option signal)
# - GRAPH_QS_W=0.6               (question→sentence bonus when sentence supports option)
# - GRAPH_MENTIONS_W=1.0
# - GRAPH_CN_W=0.6
# - GRAPH_IMPLIES_W=0.25
# - GRAPH_NEG_PENAL=1.0
# - GRAPH_NUM_BONUS=0.7          (number-match bonus)
# - GRAPH_NUM_MISMATCH=-0.9      (number-mismatch penalty)
# - GRAPH_PHRASE_BONUS=0.6       (bigram/trigram phrase bonus)
# - GRAPH_MIN_OVERLAP=0.06
# - GRAPH_EXCL_PENAL=0.45        (mutual exclusivity penalty between options)
# - GRAPH_OVERCONF_CAP=0.90      (cap for a single option prob before fusion; 0..1)
# - GRAPH_AOA_PUSH=0.7           ("all of the above" bias when ≥2 others have good evidence)
# - GRAPH_NOTA_PUSH=0.6          ("none of the above" bias when others have weak evidence)
# - GRAPH_STOPWORDS="a,an,the,of,to,in,for,on,with,by,and,or,if,then"
#
# Notes:
# - Produces: {"id", "option_scores", "support_chains", "passage_sentences"}
# - Coordinator accepts key "option_scores" (and aliases), so we keep that name.

import os, json, re, math
from collections import defaultdict, Counter
import redis

# --------------------------- Redis ---------------------------
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
IN_CH = ["user_input", "concept_extracted"]
OUT_CH = "graph_reasoned"
r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

# --------------------------- Regex / Lexicons ---------------------------
_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"“(])')
_WORDS = re.compile(r"[a-zA-Z0-9]+")
_NUMS = re.compile(r"\d+(?:\.\d+)?")

NEG = {
    "no","not","never","none","cannot","can't","won't","doesn't","isn't","aren't",
    "wasn't","weren't","don't","didn't","without","neither","nor"
}
IMPLIES_CUES = {
    "if","then","implies","only if","therefore","hence","thus","so that","as a result","consequently"
}

EXCL_PAIRS = [
    {"higher","lower"}, {"increase","decrease"}, {"more","less"}, {"before","after"},
    {"true","false"}, {"accept","reject"}, {"always","never"}, {"possible","impossible"}
]

# --------------------------- Tunables ---------------------------
SENT_LIMIT     = int(os.getenv("GRAPH_SENT_LIMIT", "12"))
EVIDENCE_CAP   = int(os.getenv("GRAPH_EVIDENCE_CAP", "3"))
TOPK           = int(os.getenv("GRAPH_TOPK", "3"))
TEMP           = float(os.getenv("GRAPH_TEMP", "0.5"))

QO_W           = float(os.getenv("GRAPH_QO_W", "1.2"))
QS_W           = float(os.getenv("GRAPH_QS_W", "0.6"))
MENTIONS_W     = float(os.getenv("GRAPH_MENTIONS_W", "1.0"))
CN_W           = float(os.getenv("GRAPH_CN_W", "0.6"))
IMPLIES_W      = float(os.getenv("GRAPH_IMPLIES_W", "0.25"))
NEG_PENAL      = float(os.getenv("GRAPH_NEG_PENAL", "1.0"))
NUM_BONUS      = float(os.getenv("GRAPH_NUM_BONUS", "0.7"))
NUM_MISMATCH   = float(os.getenv("GRAPH_NUM_MISMATCH", "-0.9"))
PHRASE_BONUS   = float(os.getenv("GRAPH_PHRASE_BONUS", "0.6"))
MIN_OVERLAP    = float(os.getenv("GRAPH_MIN_OVERLAP", "0.06"))
EXCL_PENAL     = float(os.getenv("GRAPH_EXCL_PENAL", "0.45"))
OVERCONF_CAP   = float(os.getenv("GRAPH_OVERCONF_CAP", "0.90"))
AOA_PUSH       = float(os.getenv("GRAPH_AOA_PUSH", "0.7"))
NOTA_PUSH      = float(os.getenv("GRAPH_NOTA_PUSH", "0.6"))

STOPWORDS = set([s.strip().lower() for s in os.getenv(
    "GRAPH_STOPWORDS", "a,an,the,of,to,in,for,on,with,by,and,or,if,then"
).split(",") if s.strip()])

print(
    "[GraphReasoner] Using:"
    f" SENT_LIMIT={SENT_LIMIT}, EVIDENCE_CAP={EVIDENCE_CAP}, TOPK={TOPK}, TEMP={TEMP},"
    f" QO_W={QO_W}, QS_W={QS_W}, MENTIONS_W={MENTIONS_W}, CN_W={CN_W}, IMPLIES_W={IMPLIES_W},"
    f" NEG_PENAL={NEG_PENAL}, NUM_BONUS={NUM_BONUS}, NUM_MISMATCH={NUM_MISMATCH}, PHRASE_BONUS={PHRASE_BONUS},"
    f" MIN_OVERLAP={MIN_OVERLAP}, EXCL_PENAL={EXCL_PENAL}, OVERCONF_CAP={OVERCONF_CAP},"
    f" AOA_PUSH={AOA_PUSH}, NOTA_PUSH={NOTA_PUSH}"
)

# --------------------------- Helpers ---------------------------
def sent_split(passage: str, limit: int = SENT_LIMIT):
    if not passage: return []
    try:
        sents = [s.strip() for s in _SENT_SPLIT.split(passage.strip()) if len(s.strip()) > 3]
        return sents[:max(0, limit)]
    except Exception:
        return [passage.strip()][:max(0, limit)]

def words(s: str):
    return [w.lower() for w in _WORDS.findall(s or "")]

def bag_words(s: str):
    return set(w for w in words(s) if w not in STOPWORDS)

def nums_in(s: str):
    return set(_NUMS.findall(s or ""))

def jaccard(a_set, b_set) -> float:
    if not a_set or not b_set: return 0.0
    inter = len(a_set & b_set)
    if inter == 0: return 0.0
    return inter / float(len(a_set | b_set))

def contains_neg(s: str) -> bool:
    toks = words(s)
    return any(t in NEG for t in toks)

def normalize_options(payload: dict) -> dict:
    out = {k: "" for k in "ABCD"}
    if isinstance(payload.get("options_dict"), dict):
        for k in "ABCD":
            out[k] = (payload["options_dict"].get(k, "") or "").strip()
        return out
    opts = payload.get("options") or []
    head = re.compile(r"^\s*([A-D])[\.\)]\s*(.*)$")
    for i, raw in enumerate(opts[:4]):
        k = "ABCD"[i]
        s = str(raw or "")
        m = head.match(s)
        out[k] = (m.group(2).strip() if m else s.strip())
    return out

def ngrams(tokens, n):
    return set([" ".join(tokens[i:i+n]) for i in range(len(tokens)-n+1)]) if n>0 else set()

# Concept surfaces cache (from ConceptAgent)
concept_cache = {}   # id -> set of tokens
def cache_concepts_from_payload(payload: dict):
    sid = payload.get("id") or ""
    if not sid: return
    concepts = payload.get("concepts") or []
    surf = set()
    for c in concepts:
        text = (c.get("concept") if isinstance(c, dict) else str(c)) or ""
        for w in bag_words(text):
            if len(w) > 2: surf.add(w)
    if surf: concept_cache[sid] = surf

# --------------------------- Core scoring ---------------------------
def score_options(passage: str, question: str, options: dict, sid: str):
    sents = sent_split(passage, SENT_LIMIT)
    q_bag = bag_words(question)
    q_nums = nums_in(question)
    opt_bags = {k: bag_words(options.get(k, "")) for k in "ABCD"}
    opt_nums = {k: nums_in(options.get(k, "")) for k in "ABCD"}
    conc = concept_cache.get(sid, set())

    # Build sentence term stats for IDF
    sent_bags = [bag_words(s) for s in sents]
    df = Counter()
    for sb in sent_bags:
        for t in sb: df[t] += 1
    N = max(1, len(sents))
    idf = {t: math.log(1.0 + N / (1.0 + df[t])) for t in df}  # smooth idf

    def wjaccard(a_set, b_set) -> float:
        if not a_set or not b_set: return 0.0
        inter = a_set & b_set
        if not inter: return 0.0
        num = sum(idf.get(t, 0.0) for t in inter)
        den = sum(idf.get(t, 0.0) for t in (a_set | b_set)) + 1e-9
        return num / den

    # Pre-compute sentence meta
    meta = []
    for s, sb in zip(sents, sent_bags):
        meta.append({
            "text": s,
            "bag": sb,
            "neg": contains_neg(s),
            "implies": any(c in s.lower() for c in IMPLIES_CUES),
            "q_overlap": wjaccard(sb, q_bag),
            "nums": nums_in(s)
        })

    # Collect contributions per option across sentences
    per_opt_contribs = {k: [] for k in "ABCD"}
    per_opt_ev = {k: [] for k in "ABCD"}  # raw evidence items to later trim

    for k in "ABCD":
        ob = opt_bags[k]
        ob_toks = words(options.get(k,""))
        ob_bi = ngrams(ob_toks, 2)
        ob_tri = ngrams(ob_toks, 3)
        opt_neg = any(t in NEG for t in ob)
        qo = wjaccard(q_bag, ob)                      # question ↔ option
        base_from_qo = QO_W * qo

        for m in meta:
            ov = wjaccard(m["bag"], ob)               # sentence ↔ option (IDF-weighted)
            if ov < MIN_OVERLAP:
                continue

            contrib = MENTIONS_W * ov
            ev_type = "MENTIONS"

            # phrase bonus: bigrams/trigrams appearing verbatim in the sentence
            s_lower = m["text"].lower()
            if any(p in s_lower for p in ob_tri if len(p) > 3):
                contrib += PHRASE_BONUS * 1.1
                ev_type = "PHRASE3"
            elif any(p in s_lower for p in ob_bi if len(p) > 3):
                contrib += PHRASE_BONUS
                if ev_type == "MENTIONS": ev_type = "PHRASE2"

            # concept cue
            if conc and (m["bag"] & conc) and (ob & conc):
                contrib += CN_W
                if ev_type == "MENTIONS": ev_type = "CN_CUE"

            # if/then cue
            if m["implies"]:
                contrib += IMPLIES_W
                if ev_type == "MENTIONS": ev_type = "IMPLIES"

            # numeric alignment (if question/option provide numbers)
            if opt_nums[k] or q_nums:
                s_nums = m["nums"]
                match = (s_nums & (opt_nums[k] or q_nums))
                if match:
                    contrib += NUM_BONUS
                    if ev_type == "MENTIONS": ev_type = "NUM_MATCH"
                elif (opt_nums[k] or q_nums) and s_nums:
                    contrib += NUM_MISMATCH  # penalize mismatched numbers
                    ev_type = "NUM_MISMATCH"

            # negation XOR penalty
            if m["neg"] ^ opt_neg:
                contrib -= NEG_PENAL * (0.5 + 0.5 * ov)
                ev_type = "NEG-MISMATCH"

            # question ↔ sentence bonus (only if this sentence already supports the option)
            if m["q_overlap"] > 0:
                contrib += QS_W * m["q_overlap"]

            per_opt_contribs[k].append((contrib, m["text"], ev_type))
            per_opt_ev[k].append({"prem": f"\"{m['text']}\"", "edge": ev_type, "score": contrib})

        # Always include the direct Q↔O pressure
        if base_from_qo != 0.0:
            per_opt_contribs[k].append((base_from_qo, "<Q↔O>", "QO"))

    # Top-K pooling and mutual exclusivity
    logits = {}
    keys = ["A","B","C","D"]
    raw_evidence = {k: [] for k in keys}

    # 1) Pool: keep top-K contributing sentences per option
    for k in keys:
        contribs = sorted(per_opt_contribs[k], key=lambda x: x[0], reverse=True)
        topk = contribs[:max(1, TOPK)]
        logits[k] = sum(c for c, _, _ in topk)
        # keep evidence candidates corresponding to topk
        topset = set(t for _, t, _ in topk)
        raw_evidence[k] = [e for e in per_opt_ev[k] if (e["prem"].strip('"') in topset) or (e["prem"] == "\"<Q↔O>\"")]

    # 2) Mutual exclusivity: penalize options whose evidence sentences overlap heavily
    def text2bag(txt): return bag_words(txt)
    for k in keys:
        for j in keys:
            if k == j: continue
            overlap_hits = 0
            for e1 in raw_evidence[k]:
                for e2 in raw_evidence[j]:
                    t1 = e1["prem"].strip('"')
                    t2 = e2["prem"].strip('"')
                    if not t1 or not t2 or t1 == "<Q↔O>" or t2 == "<Q↔O>":
                        continue
                    if jaccard(text2bag(t1), text2bag(t2)) >= 0.5:
                        overlap_hits += 1
            if overlap_hits:
                logits[k] -= EXCL_PENAL * overlap_hits

    # 2b) Content exclusivity: if option text pairs contain opposite cues, discourage ties
    def has_cue_pair(sa, sb):
        a = set(words(sa)); b = set(words(sb))
        for pair in EXCL_PAIRS:
            if (pair & a) and (pair & b):
                return True
        return False
    for k in keys:
        for j in keys:
            if k == j: continue
            if has_cue_pair(options.get(k,""), options.get(j,"")):
                # pull down the weaker of the two slightly to break ties
                if logits[k] < logits[j]:
                    logits[k] -= EXCL_PENAL * 0.5

    # 3) Softmax over logits
    vec = [float(logits[k]) for k in keys]
    m = max(vec) if vec else 0.0
    exps = [math.exp((v - m) / max(1e-6, TEMP)) for v in vec]
    s = sum(exps) or 1.0
    probs = [v/s for v in exps]

    # Optional cap to avoid overconfidence before fusion
    if OVERCONF_CAP > 0 and OVERCONF_CAP < 1.0:
        capped = [min(p, OVERCONF_CAP) for p in probs]
        total = sum(capped) or 1.0
        probs = [c/total for c in capped]

    option_scores = {k: float(probs[i]) for i, k in enumerate(keys)}

    # 4) Meta-choice heuristics: "All of the above" / "None of the above"
    #    Apply as a *small* logit adjustment before final normalization to avoid hijacking.
    opt_texts = {k: (options.get(k,"") or "").lower() for k in keys}
    idx_map = {k:i for i,k in enumerate(keys)}

    def renorm_with_bump(bumps):
        # bumps: dict key->delta_logit
        for k,dl in bumps.items():
            vec[idx_map[k]] += dl
        m2 = max(vec) if vec else 0.0
        ex2 = [math.exp((v - m2) / max(1e-6, TEMP)) for v in vec]
        s2 = sum(ex2) or 1.0
        probs2 = [v/s2 for v in ex2]
        if OVERCONF_CAP > 0 and OVERCONF_CAP < 1.0:
            capped = [min(p, OVERCONF_CAP) for p in probs2]
            tot = sum(capped) or 1.0
            probs2 = [c/tot for c in capped]
        return {k: float(probs2[idx_map[k]]) for k in keys}

    # AOA (all/both of the above)
    aoa_key = next((k for k,t in opt_texts.items() if "all of the above" in t or "both of the above" in t), None)
    if aoa_key:
        # if at least two non-meta options have decent pooled evidence (logits above median), nudge AOA
        non_meta = [k for k in keys if k != aoa_key]
        thresh = sorted([logits[k] for k in non_meta])[len(non_meta)//2] if non_meta else 0.0
        strong = [k for k in non_meta if logits[k] > max(thresh, 0.0)]
        if len(strong) >= 2:
            # bump AOA a bit; small negative to the weakest conflicting one
            bumps = {aoa_key: AOA_PUSH}
            option_scores = renorm_with_bump(bumps)

    # NOTA (none of the above)
    nota_key = next((k for k,t in opt_texts.items() if "none of the above" in t or "no of the above" in t), None)
    if nota_key:
        non_meta = [k for k in keys if k != nota_key]
        # if everybody is weak (below a small percentile), nudge NOTA
        if all(logits[k] < (m - 0.25) for k in non_meta):  # weak signal overall
            bumps = {nota_key: NOTA_PUSH}
            option_scores = renorm_with_bump(bumps)

    # Evidence trimming: prioritize strong & diverse cues
    priority = {"PHRASE3": 0, "PHRASE2": 1, "NUM_MATCH": 2, "CN_CUE": 3, "IMPLIES": 4, "MENTIONS": 5, "NEG-MISMATCH": 6, "NUM_MISMATCH": 7, "QO": 8}
    trimmed = {}
    for k in keys:
        items = sorted(raw_evidence[k], key=lambda d: (priority.get(d.get("edge","QO"), 9), -d.get("score",0)))
        keep, seen = [], set()
        for it in items:
            prem = it.get("prem","")
            if prem in seen:
                continue
            keep.append({"prem": prem, "edge": it.get("edge","")})
            seen.add(prem)
            if len(keep) >= EVIDENCE_CAP: break
        trimmed[k] = keep

    return option_scores, trimmed, sents

# --------------------------- Main loop ---------------------------
def run():
    pub = r.pubsub(ignore_subscribe_messages=True)
    pub.subscribe(*IN_CH)
    print(f"[GraphReasoner] subscribed: {IN_CH}")

    for msg in pub.listen():
        try:
            ch = msg.get("channel"); data = msg.get("data")
            if isinstance(ch, bytes): ch = ch.decode()
            if isinstance(data, bytes): data = data.decode()

            payload = {}
            if isinstance(data, str) and data.strip().startswith("{"):
                try: payload = json.loads(data)
                except Exception: payload = {}

            sid = payload.get("id","")
            if not sid:
                continue

            if ch == "concept_extracted":
                cache_concepts_from_payload(payload)
                continue

            passage = (payload.get("passage")
                       or payload.get("raw_passage")
                       or payload.get("input_passage")
                       or "").strip()
            if not passage:
                continue

            question = payload.get("question", "") or payload.get("raw_question", "")
            options  = normalize_options(payload)

            scores, chains, sents = score_options(passage, question, options, sid)

            out = {
                "id": sid,
                "option_scores": scores,          # Coordinator picks this up
                "support_chains": chains,         # "A"/"B"/"C"/"D"
                "passage_sentences": sents[:6],
            }
            r.publish(OUT_CH, json.dumps(out, ensure_ascii=False))
            r.set(f"graph_reasoned:{sid}", json.dumps(out, ensure_ascii=False))
            print(f"[GraphReasoner] published for id={sid}: {scores}")

        except Exception as e:
            print("[GraphReasoner] error:", e)

if __name__ == "__main__":
    run()
