"""Reconstruction metrics, shared by scripts/recon_eval.py (test) and the val check in scripts/train.py.

token_f1      : SQuAD-style token F1 between rewrite and original
entity recall : entities of the ORIGINAL that reappear in the rewrite. Entities = spaCy en_core_web_sm NER plus
                digit strings it misses (type CODE: model numbers, IDs, coordinates), see entity_spans();
                matched as whole strings after lowercasing and turning punctuation into spaces, so
                "John Buck Co." is one unit, "40" does not match "402", and "498-unit" still contains "498". Reported overall, for name-like and number-like types, and
                per NER type (the same kind of per-type entity-preservation analysis used in prompt-compression work).
"""
import re
from functools import lru_cache

from src.metrics import norm

NAME_TYPES = {"PERSON", "ORG", "GPE", "LOC", "NORP", "FAC", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE"}
NUMBER_TYPES = {"DATE", "TIME", "CARDINAL", "QUANTITY", "MONEY", "PERCENT", "ORDINAL", "CODE"}
# strings containing digits (model numbers, IDs, coordinates, amounts): "S-2", "162/2", "33.449324", "1-2"
CODE = re.compile(r"[A-Za-z0-9]*\d[A-Za-z0-9]*(?:[-./:,][A-Za-z0-9]*\d[A-Za-z0-9]*)*")


@lru_cache(maxsize=None)
def _nlp():
    import spacy
    return spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])


def token_f1(pred, ref):
    p, r = norm(pred).split(), norm(ref).split()
    common = sum(min(p.count(w), r.count(w)) for w in set(p))
    return 0.0 if common == 0 else 2 * common / (len(p) + len(r))


def _words(t):
    return " ".join(re.sub(r"[^\w]+", " ", t.lower()).split())


def contains_entity(text, ent):
    e = _words(ent)
    return bool(e) and f" {e} " in f" {_words(text)} "


def entity_spans(text, doc=None):
    """[(start, end, type)]: spaCy named entities plus digit strings spaCy missed (type CODE).
    The one entity definition shared by the metrics and by entity-weighted training."""
    doc = doc if doc is not None else _nlp()(text)
    spans = [(e.start_char, e.end_char, e.label_) for e in doc.ents]
    for m in CODE.finditer(text):
        if not any(a < m.end() and m.start() < b for a, b, _ in spans):
            spans.append((m.start(), m.end(), "CODE"))
    return sorted(spans)


def entities(texts):
    """Distinct (entity text, type) per text."""
    texts = list(texts)
    return [sorted({(t[a:b], lab) for a, b, lab in entity_spans(t, doc) if norm(t[a:b])})
            for t, doc in zip(texts, _nlp().pipe(texts))]


def entity_hits(refs, preds):
    """Per pair: list of (type, kept) for every entity of the original."""
    return [[(lab, contains_entity(p, txt)) for txt, lab in ents] for ents, p in zip(entities(refs), preds)]


def recall(hits, types=None):
    sel = [k for lab, k in hits if types is None or lab in types]
    return None if not sel else sum(sel) / len(sel)
