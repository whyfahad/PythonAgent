
import json
import requests
import numpy as np
import redis
import spacy
import torch
from typing import Dict, List, Tuple, Any
from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
from sklearn.metrics.pairwise import cosine_similarity

# -------------------- Redis channels --------------------
r = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)
CHANNEL_USER_INPUT = "user_input"
CHANNEL_CONCEPT_OUT = "concept_extracted"
CHANNEL_TASK_PLAN = "task_plan"

# -------------------- NLP / Embeddings --------------------
nlp = spacy.load("en_core_web_sm")
embedding_model = TextToEmbeddingModelPipeline(
    encoder="text_sonar_basic_encoder",
    tokenizer="text_sonar_basic_encoder",
    device=torch.device("cpu"),
    dtype=torch.float32,
)

# -------------------- External endpoints --------------------
CONCEPTNET_BASE = "http://api.conceptnet.io"
WIKIDATA_SEARCH = "https://www.wikidata.org/w/api.php"
WIKIDATA_ENTITY = "https://www.wikidata.org/wiki/Special:EntityData/{qid}.json"

planner_active = {"concept_extraction": True}

# Allow-list to rescue important domain entities even if similarity low
CORE_ENTITY_HINTS = {
    "ascetic", "ascetics", "vegetarian", "vegetarians", "anxi", "zhenyuan", "guo shu"
}

# Phrases that are too generic to map to a precise Wikidata item
GENERIC_PHRASE_SUFFIXES = {
    "people", "person", "someone", "somebody", "something", "things",
    "place", "places", "stuff", "concept", "idea", "topic"
}
GENERIC_PHRASE_STARTERS = {"all", "any", "every", "each", "some", "the"}
GENERIC_SINGLE_TOKENS = {"today", "yesterday", "tomorrow"}

# ConceptNet relation whitelist with weights (used in 1-hop expansion)
REL_WHITELIST_WEIGHTS: Dict[str, float] = {
    "IsA": 0.7,
    "PartOf": 0.6,
    "UsedFor": 0.6,
    "AtLocation": 0.4,
    "Causes": 0.9,
    "HasSubevent": 0.9,
    "Prevents": 0.5,
    "Desires": 0.5,
    "RelatedTo": 0.3,
}

# -------------------- helpers --------------------
def _slug_en(s: str) -> str:
    return s.strip().lower().replace(" ", "_")

def _normalize_mcq_block(s: str) -> str:
    # helps spaCy split options as separate spans
    return (s.replace("\r\n", "\n")
            .replace("A)", " A) ")
            .replace("B)", " B) ")
            .replace("C)", " C) ")
            .replace("D)", " D) ")
            .replace("A.", " A. ")
            .replace("B.", " B. ")
            .replace("C.", " C. ")
            .replace("D.", " D. "))

def _clean_passage_question_block(payload: dict) -> str:
    """
    Build a clean text for concept extraction:
    - Include Passage (if present)
    - Include Question
    - Append Options on separate lines (no duplicated prefixes)
    - Append Query line if present
    """
    parts = []
    if payload.get("passage") or payload.get("raw_passage"):
        parts.append(f"Passage: {payload.get('passage') or payload.get('raw_passage')}")
    if payload.get("question") or payload.get("raw_question"):
        parts.append(f"Question: {payload.get('question') or payload.get('raw_question')}")

    opts = payload.get("options") or []
    if isinstance(opts, list) and opts:
        norm_opts = []
        for idx, opt in enumerate(opts[:4]):
            s = str(opt).strip()
            # if not labelled, add A./B./C./D.
            if not (len(s) > 2 and s[0] in "ABCD" and s[1] in {".", ")"}):
                s = f"{chr(ord('A') + idx)}. {s}"
            # collapse rare "A. A. foo" to "A. foo"
            if len(s) > 6 and s[0] in "ABCD" and s[1:3] in {". ", ") "} and s[3:7].upper() in {"A. ", "B. ", "C. ", "D. "}:
                s = f"{s[0:3]}{s[7:]}"
            norm_opts.append(s)
        parts.append("Options:\n" + "\n".join(norm_opts))

    if payload.get("query"):
        parts.append(f"Query: {payload['query']}")

    text = "\n".join(parts).strip()
    return _normalize_mcq_block(text) if text else ""

def extract_contextual_concepts(text: str) -> List[str]:
    doc = nlp(text)
    concepts = set()

    # Noun chunks (prefer >1 token chunks)
    for chunk in doc.noun_chunks:
        if len(chunk) > 1 or chunk.root.pos_ not in ['DET', 'PRON']:
            concepts.add(chunk.text.lower())

    # Named entities
    concepts.update(ent.text.lower() for ent in doc.ents)

    # Content words (verbs, adjectives, adverbs, proper nouns, nouns)
    concepts.update(
        token.lemma_.lower()
        for token in doc
        if token.pos_ in ['VERB','ADJ','ADV','PROPN','NOUN'] and not token.is_stop and token.is_alpha
    )

    # Remove super-short / trivial
    return list({c.strip().lower() for c in concepts if len(c) > 1})

def get_sentence_embedding(text: str) -> np.ndarray:
    emb = embedding_model.predict([text], source_lang="eng_Latn")
    return emb[0]

def get_concept_embeddings(concepts: List[str]) -> np.ndarray:
    if not concepts:
        return np.array([])
    return embedding_model.predict(concepts, source_lang="eng_Latn")

def rank_concepts_by_similarity(sentence_embedding: np.ndarray, concepts: List[str], concept_embeddings: np.ndarray):
    if len(concepts) == 0 or len(concept_embeddings) == 0:
        return []
    sims = cosine_similarity([sentence_embedding], concept_embeddings)[0]
    return sorted(zip(concepts, map(float, sims)), key=lambda x: x[1], reverse=True)

def _is_generic_phrase(label: str) -> bool:
    """
    Heuristics to avoid mapping generic phrases to Wikidata.
    """
    s = label.strip().lower()
    if s in GENERIC_SINGLE_TOKENS:
        return True
    toks = s.split()
    if len(toks) <= 1:
        return s in GENERIC_SINGLE_TOKENS
    if toks[0] in GENERIC_PHRASE_STARTERS:
        return True
    if toks[-1] in GENERIC_PHRASE_SUFFIXES:
        return True
    if any(t in {"thing", "things"} for t in toks):
        return True
    if s.startswith("all ") and (" people" in s or " person" in s):
        return True
    return False

def filter_junk_concepts(ranked: List[Tuple[str, float]], similarity_threshold: float = 0.06) -> List[Tuple[str, float]]:
    clean, seen = [], set()
    for concept, score in ranked:
        c = concept.strip().lower()
        if len(c) <= 1:
            continue
        if any(p in c for p in ['\\n','\\','{','}','[',']',':','"',"'", "http","_","—","…","”","“"]):
            continue
        if score < similarity_threshold and c not in CORE_ENTITY_HINTS:
            continue
        if c in seen:
            continue
        seen.add(c)
        clean.append((c, score))
    return clean

def conceptnet_relations_for_word(label: str, limit_per_word: int = 5) -> List[Tuple[str, str]]:
    """
    Legacy lightweight per-word relation peek for quick UI previews.
    """
    results = []
    words = label.split()
    pos_filter = {'NOUN','VERB','ADJ','ADV','PROPN'}
    filtered_words = [t.text for t in nlp(label) if t.pos_ in pos_filter]
    query_words = filtered_words if filtered_words else words

    for word in query_words:
        try:
            url = f"{CONCEPTNET_BASE}/c/en/{_slug_en(word)}"
            resp = requests.get(url, timeout=5)
            if resp.status_code == 200:
                edges = resp.json().get('edges', [])
                results.extend([
                    (e['rel']['label'], e['end']['label'])
                    for e in edges[:limit_per_word]
                    if e['rel']['label'] not in ['ExternalURL','dbpedia']
                ])
        except Exception:
            pass
        if len(results) >= limit_per_word:
            break
    return results[:limit_per_word]

def _wikidata_first_hit(label: str) -> Dict[str, Any]:
    try:
        params = {
            "action": "wbsearchentities",
            "search": label,
            "language": "en",
            "format": "json",
            "limit": 1
        }
        resp = requests.get(WIKIDATA_SEARCH, params=params, timeout=5)
        data = resp.json() if resp.status_code == 200 else {}
        if data.get("search"):
            return data["search"][0]
    except Exception:
        pass
    return {}

def _should_accept_wikidata(label: str, hit: Dict[str, Any], ner_hint: str) -> bool:
    """
    Strict acceptance rules to prevent random QIDs:
    - Reject if the phrase is generic (heuristics)
    - Require exact (casefold) label match OR a 'match' of type 'label'
    """
    if not hit:
        return False
    if _is_generic_phrase(label):
        return False

    lbl_norm = label.strip().casefold()
    hit_label = str(hit.get("label", "")).strip().casefold()
    exact_name_match = (lbl_norm == hit_label)

    match_info = hit.get("match") or {}
    match_is_label = (isinstance(match_info, dict) and match_info.get("type") == "label")

    if not (exact_name_match or match_is_label):
        return False
    return True

def canonicalize_concept(label: str, ner_hint: str = "") -> Dict[str, Any]:
    """
    Returns:
      {
        "concept": <surface>,
        "concept_id": "cn:/c/en/x_y"  (prefer cn: for pipeline consistency)
        "ids": {"wikidata": Qxxx or None, "conceptnet": "/c/en/x_y"}
      }
    """
    ids = {"wikidata": None, "conceptnet": f"/c/en/{_slug_en(label)}"}
    concept_id = f"cn:{ids['conceptnet']}"
    if not _is_generic_phrase(label):
        hit = _wikidata_first_hit(label)
        if _should_accept_wikidata(label, hit, ner_hint):
            qid = hit.get("id")
            if qid and str(qid).startswith("Q"):
                ids["wikidata"] = qid
                # keep concept_id as cn: to keep downstream consistent
    return {"concept": label, "concept_id": concept_id, "ids": ids}

def define_concept(label: str, ids: Dict[str, Any]) -> str:
    qid = ids.get("wikidata")
    if qid:
        try:
            resp = requests.get(WIKIDATA_ENTITY.format(qid=qid), timeout=5)
            if resp.status_code == 200:
                entity = resp.json()["entities"][qid]
                desc = entity.get("descriptions", {}).get("en", {}).get("value", "")
                if desc:
                    return desc
        except Exception:
            pass
    try:
        url = f"{CONCEPTNET_BASE}{ids.get('conceptnet', '')}"
        resp = requests.get(url, timeout=5)
        if resp.status_code == 200:
            for e in resp.json().get("edges", []):
                if e.get("rel", {}).get("label") == "DefinedAs":
                    gloss = e.get("surfaceText") or e.get("end", {}).get("label")
                    if gloss:
                        return gloss.strip().strip('"')
    except Exception:
        pass
    return f"A concept related to '{label}'."

def parse_user_message(raw: Any) -> Tuple[str, str, list, str]:
    """
    Returns (text_for_extraction, id, options, task_type)
    - Builds a clean Passage/Question/Options/Query block when payload is dict
    """
    if isinstance(raw, dict):
        qid = raw.get("id", "")
        task_type = (raw.get("task_type") or "").lower()
        text = _clean_passage_question_block(raw)
        return text, qid, raw.get("options", []), task_type

    s = str(raw or "").strip()
    return s, "", [], ""

def _collect_ner_hints(text: str) -> Dict[str, str]:
    """
    Map surface spans -> NER labels (PERSON, ORG, GPE, etc.)
    Used to optionally guide Wikidata acceptance.
    """
    hints = {}
    doc = nlp(text)
    for ent in doc.ents:
        hints[ent.text.lower()] = ent.label_
    return hints

# -------------------- Per-source span extraction --------------------
def _extract_spans(text: str) -> List[Tuple[str, Tuple[int, int]]]:
    spans: List[Tuple[str, Tuple[int, int]]] = []
    if not text:
        return spans
    doc = nlp(text)

    for chunk in doc.noun_chunks:
        if len(chunk) > 1 or chunk.root.pos_ not in {"DET", "PRON"}:
            spans.append((chunk.text, (chunk.start_char, chunk.end_char)))

    for ent in doc.ents:
        spans.append((ent.text, (ent.start_char, ent.end_char)))

    for tok in doc:
        if tok.is_stop or not tok.is_alpha:
            continue
        if tok.pos_ in {"VERB", "ADJ", "ADV", "PROPN", "NOUN"}:
            spans.append((tok.lemma_, (tok.idx, tok.idx + len(tok.text))))
    return spans

# -------------------- ConceptNet 1-hop expansion --------------------
def _cn_node_from_surface(surface: str) -> str:
    return f"/c/en/{_slug_en(surface)}"

def _expand_one_hop_cn(node: str, max_edges: int = 6) -> List[Dict[str, Any]]:
    """
    node: ConceptNet node string like "/c/en/earthworm"
    Returns pruned edges [{h, r, t, weight}], weight = cn_weight * whitelist_weight
    """
    out: List[Dict[str, Any]] = []
    try:
        url = f"{CONCEPTNET_BASE}{node}"
        resp = requests.get(url, timeout=6)
        if resp.status_code != 200:
            return out
        edges = resp.json().get("edges", []) or []
        seen = set()
        for e in edges:
            rel = (e.get("rel") or {}).get("label") or ""
            if rel not in REL_WHITELIST_WEIGHTS:
                continue

            # English only
            start = e.get("start") or {}
            end = e.get("end") or {}
            if start.get("language") != "en" or end.get("language") != "en":
                continue

            s_id = start.get("@id") or start.get("id") or ""
            t_id = end.get("@id") or end.get("id") or ""
            if not s_id or not t_id:
                continue

            # Normalize to cn: ids; try to keep input node as head
            h = f"cn:{s_id}"
            t = f"cn:{t_id}"
            if s_id != node and t_id == node:
                h, t = f"cn:{node}", f"cn:{s_id}"

            key = (h, rel, t)
            if key in seen:
                continue
            seen.add(key)

            cn_w = float(e.get("weight", 1.0))
            rel_w = REL_WHITELIST_WEIGHTS.get(rel, 0.0)
            w = round(cn_w * rel_w, 4)
            if w <= 0.0:
                continue

            out.append({"h": h, "r": rel, "t": t, "weight": w})
            if len(out) >= max_edges:
                break
    except Exception:
        return out
    return out

# -------------------- main loop --------------------
def run():
    pub = r.pubsub(ignore_subscribe_messages=True)
    pub.subscribe(CHANNEL_USER_INPUT, CHANNEL_TASK_PLAN)
    print(f"[ConceptAgent] subscribed: {CHANNEL_USER_INPUT}, {CHANNEL_TASK_PLAN}")

    for message in pub.listen():
        try:
            ch = message.get("channel")
            data = message.get("data")
            if isinstance(ch, bytes): ch = ch.decode()
            if isinstance(data, bytes): data = data.decode()

            if ch == CHANNEL_TASK_PLAN:
                try:
                    plan = json.loads(data)
                    agents = plan.get("planned_agents", [])
                    planner_active["concept_extraction"] = ("concept_extraction" in agents or "concept" in agents) if agents else True
                except Exception:
                    pass
                continue

            if ch != CHANNEL_USER_INPUT:
                continue

            try:
                payload = json.loads(data) if data and data.strip().startswith("{") else data
            except Exception:
                payload = data

            text, qid, _opts, _task = parse_user_message(payload)
            if not text:
                continue
            if not planner_active.get("concept_extraction", True):
                continue

            # Also keep separate fields for per-source span mapping
            passage = (payload.get("passage") or payload.get("raw_passage") or "") if isinstance(payload, dict) else ""
            question = (payload.get("question") or payload.get("raw_question") or "") if isinstance(payload, dict) else ""
            options = (payload.get("options") or []) if isinstance(payload, dict) else []

            # --------------- SONAR embeddings + concept mining ---------------
            sent_emb = get_sentence_embedding(text)
            raw_concepts = extract_contextual_concepts(text)
            raw_emb = get_concept_embeddings(raw_concepts)
            ranked = rank_concepts_by_similarity(sent_emb, raw_concepts, raw_emb)
            filtered = filter_junk_concepts(ranked, similarity_threshold=0.06)
            labels = [c for c, _ in filtered]

            # --------------- NER hints to guide Wikidata acceptance ---------------
            ner_hints = _collect_ner_hints(text)

            # --------------- per-source spans to attach source + span_pos ---------------
            concepts_map: Dict[str, Dict[str, Any]] = {}

            def _ingest_with_source(txt: str, source: str):
                for surface, (spos, epos) in _extract_spans(txt):
                    key = surface.strip().lower()
                    if not key or len(key) <= 1:
                        continue
                    if _is_generic_phrase(key) and key not in CORE_ENTITY_HINTS:
                        continue
                    if key not in concepts_map:
                        concepts_map[key] = {"source": source, "span_pos": [spos, epos]}

            if passage:
                _ingest_with_source(passage, "passage")
            if question:
                _ingest_with_source(question, "question")
            for i, o in enumerate(options[:4]):
                s = str(o or "")
                if len(s) > 3 and s[0] in "ABCD" and s[1] in {".", ")"}:
                    s = s.split(". ", 1)[1] if ". " in s else s[2:]
                _ingest_with_source(s, f"option{chr(ord('A') + i)}")

            canonical_list = []
            concept_defs: Dict[str, str] = {}
            edges_all: List[Dict[str, Any]] = []

            for label in labels:
                ner_hint = ner_hints.get(label, "")
                entry = canonicalize_concept(label, ner_hint=ner_hint)
                # attach source/span if we found it; else defaults
                src_info = concepts_map.get(label, {"source": "unknown", "span_pos": [-1, -1]})
                canonical_list.append({
                    "concept": label,
                    "concept_id": entry["concept_id"],
                    "source": src_info["source"],
                    "span_pos": src_info["span_pos"],
                })
                concept_defs[entry["concept_id"]] = define_concept(label, entry["ids"])

                # ConceptNet 1-hop edges (weighted, pruned)
                cn_node = entry["ids"].get("conceptnet") or f"/c/en/{_slug_en(label)}"
                edges_all.extend(_expand_one_hop_cn(cn_node, max_edges=6))

            # legacy light relations preview
            relations = {lbl: conceptnet_relations_for_word(lbl) for lbl in labels}
            filt_emb = get_concept_embeddings(labels)

            out = {
                "id": qid,
                "input": text,
                "concepts": canonical_list,                    # now includes source and span_pos
                "ranked_concepts": filtered,
                "conceptnet_relations": relations,              # kept for compatibility
                "concept_definitions": concept_defs,
                "categorized_concepts": {},                    # optional bucket omitted
                "sentence_embedding": sent_emb.tolist(),
                "concept_embeddings": [e.tolist() for e in filt_emb],
                "edges": edges_all,                             # new: weighted CN edges
                "relation_weights": REL_WHITELIST_WEIGHTS,      # for downstream reference
            }

            # small cache for Coordinator's preview block
            r.set("concept_definitions_last", json.dumps(concept_defs))
            r.publish(CHANNEL_CONCEPT_OUT, json.dumps(out))
            print(f"[ConceptAgent] publish → {CHANNEL_CONCEPT_OUT} | id={qid or 'n/a'} | concepts={len(canonical_list)} | edges={len(edges_all)}")

        except Exception as e:
            print("[ConceptAgent] error:", e)

if __name__ == "__main__":
    run()
