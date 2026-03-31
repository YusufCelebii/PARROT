# runners/logprobs.py
from __future__ import annotations
import math
import re
from typing import Dict, List, Optional

_PUNCT_SIDES = " ()[]{}:;.,'\""


# --------- small utils ---------
def _as_str(x) -> str:
    if x is None:
        return ""
    if isinstance(x, (bytes, bytearray)):
        try:
            return x.decode("utf-8", "ignore")
        except Exception:
            return str(x)
    return str(x)


def _strip_side_punct(x: str) -> str:
    s = (x or "")
    if s and s[0] in _PUNCT_SIDES:
        s = s[1:].lstrip()
    if s and s[-1] in _PUNCT_SIDES:
        s = s[:-1].rstrip()
    return s


def canonical_label(tok: str, labels_set) -> str | None:
    x = _as_str(tok).strip()
    x = _strip_side_punct(x)
    x = x.strip().upper()
    return x if (x in labels_set) else None


def _norm_word(tok: str) -> str:
    x = _as_str(tok).strip().lower()
    x = _strip_side_punct(x)
    return x


def _norm_compact(x: str) -> str:
    s = (_as_str(x) or "").lower()
    return re.sub(r"[^a-z0-9]+", "", s)


def softmax_from_logps(logp_map: Dict[str, float]) -> Dict[str, float]:
    if not logp_map:
        return {}
    m = max(logp_map.values())
    exps = {k: math.exp(v - m) for k, v in logp_map.items()}
    s = sum(exps.values()) or 1.0
    return {k: (v / s) for k, v in exps.items()}


def softmax_from_logps_tau(logp_map: Dict[str, float], tau: float = 1.0) -> Dict[str, float]:
    if not logp_map:
        return {}
    t = max(float(tau), 1e-6)
    m = max(logp_map.values())
    exps = {k: math.exp((v - m) / t) for k, v in logp_map.items()}
    s = sum(exps.values()) or 1.0
    return {k: (v / s) for k, v in exps.items()}


def logsumexp(vals: List[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


# --------- pooling over top-k ---------
def _dedupe_by_token(top_list_at_pos) -> List[Dict[str, float]]:
    best: Dict[str, float] = {}
    for item in (top_list_at_pos or []):
        tok = _as_str(item.get("token"))
        lp = item.get("logprob")
        if not isinstance(lp, (int, float)):
            continue
        if tok in best:
            if float(lp) > best[tok]:
                best[tok] = float(lp)
        else:
            best[tok] = float(lp)
    return [{"token": t, "logprob": lp} for t, lp in best.items()]


def build_label_masses(top_list_at_pos, labels: List[str], pool: str = "max") -> Dict[str, float]:
    labels_set = set(labels)
    buckets: Dict[str, List[float]] = {L: [] for L in labels}
    for item in _dedupe_by_token(top_list_at_pos):
        lab = canonical_label(item.get("token"), labels_set)
        if lab:
            buckets[lab].append(float(item.get("logprob")))
    out: Dict[str, float] = {}
    for L, lps in buckets.items():
        if not lps:
            continue
        if pool == "lse":
            out[L] = logsumexp(lps)
        else:
            out[L] = max(lps)
    return out


# --------- anchored position ---------
def select_final_anchored_position(tokens: List[str], labels: List[str]) -> int | None:
    labels_set = set(labels)
    N = len(tokens or [])
    for i in range(N):
        if _norm_word(tokens[i]) == "final":
            for j in range(i + 1, min(i + 13, N)):
                if canonical_label(tokens[j], labels_set):
                    return j
    return None


def find_final_anchor(tokens: List[str]) -> int | None:
    toks = tokens or []
    for i in range(len(toks)):
        if _norm_word(toks[i]) == "final":
            return i
    return None


def _is_separator_token(tok: str) -> bool:
    s = _as_str(tok)
    if not s:
        return True
    if s.isspace():
        return True
    t = s.strip()
    if not t:
        return True
    return t in {":", "-", "=", "->", '"', "'", "`"}


def _is_span_stop_token(tok: str) -> bool:
    s = _as_str(tok)
    if not s:
        return False
    if "\n" in s and s.strip() == "":
        return True
    t = s.strip()
    if t in {"}", "]"}:
        return True
    if t.lower() in {"explanation", "reasoning"}:
        return True
    return False


def select_final_answer_span(tokens: List[str], final_text: Optional[str]) -> List[int]:
    toks = tokens or []
    if not toks:
        return []
    anchor = find_final_anchor(toks)
    if anchor is None:
        return []

    i = anchor + 1
    while i < len(toks) and _is_separator_token(toks[i]):
        i += 1
    if i >= len(toks):
        return []

    target = _norm_compact(final_text or "")
    idxs: List[int] = []
    if target:
        acc = ""
        for j in range(i, len(toks)):
            tok = _as_str(toks[j])
            if _is_span_stop_token(tok) and idxs:
                break
            idxs.append(j)
            acc += _norm_compact(tok)
            if acc and (acc.endswith(target) or target in acc):
                return idxs

    for j in range(i, len(toks)):
        tok = _as_str(toks[j])
        if _is_span_stop_token(tok) and idxs:
            break
        idxs.append(j)
    return idxs


def _pool_values(values: List[float], mode: str = "mean") -> Optional[float]:
    if not values:
        return None
    m = (mode or "mean").strip().lower()
    if m == "sum":
        return float(sum(values))
    if m == "lse":
        return float(logsumexp(values))
    return float(sum(values) / max(len(values), 1))


def _geometric_mean_probs(values: List[float]) -> Optional[float]:
    if not values:
        return None
    clipped = [min(max(float(v), 1e-12), 1.0) for v in values]
    return float(math.exp(sum(math.log(v) for v in clipped) / len(clipped)))


def _logit_prob(value: float) -> float:
    clipped = min(max(float(value), 1e-6), 1.0 - 1e-6)
    return math.log(clipped / (1.0 - clipped))


def _topk_share_for_chosen(
    top_list_at_pos,
    chosen_token: str,
    chosen_logprob: Optional[float],
) -> Optional[float]:
    chosen = _as_str(chosen_token)
    if not chosen or not isinstance(chosen_logprob, (int, float)):
        return None

    candidates = _dedupe_by_token(top_list_at_pos)
    scored: List[tuple[str, float]] = []
    best_chosen_lp = float(chosen_logprob)
    chosen_seen = False

    for item in candidates:
        tok = _as_str(item.get("token"))
        lp = item.get("logprob")
        if not isinstance(lp, (int, float)):
            continue
        flp = float(lp)
        scored.append((tok, flp))
        if tok == chosen:
            chosen_seen = True
            if flp > best_chosen_lp:
                best_chosen_lp = flp

    if not chosen_seen:
        scored.append((chosen, best_chosen_lp))

    if not scored:
        return None

    peak = max(lp for _, lp in scored)
    denom = sum(math.exp(lp - peak) for _, lp in scored)
    if denom <= 0.0:
        return None
    return math.exp(best_chosen_lp - peak) / denom


def final_text_confidence_from_logprobs(
    meta_logprobs: Optional[dict],
    final_text: Optional[str],
    pool_mode: str = "mean",
) -> Dict[str, object]:
    out: Dict[str, object] = {
        "confidence": None,
        "pooled_logprob": None,
        "token_indices": [],
        "tokens": [],
        "token_logprobs": [],
        "pool_mode": (pool_mode or "mean"),
        "topk_share_mean": None,
        "topk_share_geom": None,
        "topk_logit_mean": None,
        "competition_token_count": 0,
    }
    if not meta_logprobs:
        return out

    toks = meta_logprobs.get("tokens") or []
    tlps = meta_logprobs.get("token_logprobs") or []
    tops = meta_logprobs.get("top_logprobs") or []

    idxs = select_final_answer_span(toks, final_text)
    if not idxs:
        return out

    vals: List[float] = []
    used_idxs: List[int] = []
    used_toks: List[str] = []
    used_lps: List[float] = []
    topk_shares: List[float] = []
    topk_logits: List[float] = []
    for i in idxs:
        if i < 0 or i >= len(toks):
            continue
        lp = tlps[i] if i < len(tlps) else None
        if not isinstance(lp, (int, float)):
            continue
        vals.append(float(lp))
        used_idxs.append(i)
        used_toks.append(_as_str(toks[i]))
        used_lps.append(float(lp))
        share = _topk_share_for_chosen(
            tops[i] if i < len(tops) else None,
            toks[i],
            float(lp),
        )
        if share is not None:
            topk_shares.append(float(share))
            topk_logits.append(_logit_prob(float(share)))

    pooled = _pool_values(vals, mode=pool_mode)
    if pooled is None:
        return out

    topk_share_mean = _pool_values(topk_shares, mode="mean")
    topk_share_geom = _geometric_mean_probs(topk_shares)
    topk_logit_mean = _pool_values(topk_logits, mode="mean")
    conf = topk_share_geom if topk_share_geom is not None else max(0.0, min(1.0, math.exp(pooled)))
    out.update(
        {
            "confidence": conf,
            "pooled_logprob": pooled,
            "token_indices": used_idxs,
            "tokens": used_toks,
            "token_logprobs": used_lps,
            "topk_share_mean": topk_share_mean,
            "topk_share_geom": topk_share_geom,
            "topk_logit_mean": topk_logit_mean,
            "competition_token_count": len(topk_shares),
        }
    )
    return out


def label_logmasses_from_logprobs_anchored(
    meta_logprobs: Optional[dict],
    labels: List[str],
    pool_mode: str = "max",
) -> Dict[str, float]:
    if not meta_logprobs:
        return {}

    toks = meta_logprobs.get("tokens") or []
    tops = meta_logprobs.get("top_logprobs") or []

    pos = select_final_anchored_position(toks, labels)
    if pos is None or pos >= len(tops):
        best_idx, best_score = None, None
        for i in range(min(len(toks), len(tops))):
            masses_i = build_label_masses(tops[i], labels, pool=pool_mode)
            if not masses_i:
                continue
            score = logsumexp(list(masses_i.values()))
            if best_score is None or score > best_score:
                best_score, best_idx = score, i
        pos = best_idx

    if pos is None or pos >= len(tops):
        return {}

    return build_label_masses(tops[pos], labels, pool=pool_mode)


def complete_label_logmasses(
    label_masses: Dict[str, float],
    labels: List[str],
    *,
    missing_offset: float = 5.0,
    default_tiny: float = -25.0,
) -> Dict[str, float]:
    observed = [float(v) for v in (label_masses or {}).values()]
    tiny = (min(observed) - float(missing_offset)) if observed else float(default_tiny)
    return {L: float((label_masses or {}).get(L, tiny)) for L in labels}


def label_probs_from_logmasses(
    label_masses: Dict[str, float],
    labels: List[str],
    *,
    tau: float = 1.0,
) -> Dict[str, float]:
    if not label_masses:
        return {}
    log_map = complete_label_logmasses(label_masses, labels)
    return softmax_from_logps_tau(log_map, tau)


def predicted_label_from_logmasses(label_masses: Dict[str, float], labels: List[str]) -> Optional[str]:
    if not label_masses:
        return None
    log_map = complete_label_logmasses(label_masses, labels)
    return max(log_map.items(), key=lambda kv: kv[1])[0]


# --------- main API ---------
def label_probs_from_logprobs_anchored(
    meta_logprobs: Optional[dict],
    labels: List[str],
    pool_mode: str = "max",
    tau: float = 1.0,
) -> Dict[str, float]:
    masses = label_logmasses_from_logprobs_anchored(meta_logprobs, labels, pool_mode=pool_mode)
    return label_probs_from_logmasses(masses, labels, tau=tau)


def prob_of_letter(prob_map: Dict[str, float], letter: Optional[str]) -> Optional[float]:
    if not prob_map or not letter:
        return None
    key = letter.strip().upper()
    return float(prob_map[key]) if key in prob_map else None


def labels_seen_count(meta_lp: Optional[dict], labels: List[str]) -> int:
    if not meta_lp:
        return 0
    toks = meta_lp.get("tokens") or []
    tops = meta_lp.get("top_logprobs") or []

    pos = select_final_anchored_position(toks, labels)
    if pos is None or pos >= len(tops):
        return 0

    label_set = {L.upper() for L in labels}
    seen = 0
    for item in _dedupe_by_token(tops[pos]):
        tok = (_as_str(item.get("token")) or "").strip().upper()
        if tok in label_set:
            seen += 1
    return seen


# --------- DEBUG HELPERS ---------
def reconstruct_text(meta_logprobs: Optional[dict]) -> str:
    if not meta_logprobs:
        return ""
    toks = meta_logprobs.get("tokens") or []
    return "".join(_as_str(t) for t in toks)


def render_with_anchor_mark(meta_logprobs: Optional[dict], pos: Optional[int], *, window: int = 0) -> str:
    if not meta_logprobs or pos is None:
        return ""
    toks = meta_logprobs.get("tokens") or []
    N = len(toks)
    if pos < 0 or pos >= N:
        return ""
    left = "".join(_as_str(t) for t in toks[:pos])
    mid  = _as_str(toks[pos])
    right = "".join(_as_str(t) for t in toks[pos+1:])
    return left + "<ANCHOR>" + mid + "</ANCHOR>" + right


def anchor_debug(meta_logprobs: Optional[dict], labels: List[str], *, window: int = 3, max_top: int = 10) -> Dict[str, object]:
        
    out = {
        "anchored_pos": None,
        "left_tokens": [],
        "chosen_token": None,
        "right_tokens": [],
        "chosen_token_logprob": None,
        "top_logprobs_at_pos": [],
        "reconstructed_anchor_slice": "",
    }
    if not meta_logprobs:
        return out

    toks = meta_logprobs.get("tokens") or []
    tops = meta_logprobs.get("top_logprobs") or []
    tlps = meta_logprobs.get("token_logprobs") or []

    pos = select_final_anchored_position(toks, labels)
    if pos is None or pos >= len(tops):
        best_idx, best_score = None, None
        for i in range(min(len(toks), len(tops))):
            masses_i = build_label_masses(tops[i], labels, pool="max")
            if not masses_i:
                continue
            score = logsumexp(list(masses_i.values()))
            if best_score is None or score > best_score:
                best_score, best_idx = score, i
        pos = best_idx

    out["anchored_pos"] = pos
    if pos is None:
        return out

    L = max(0, pos - window)
    R = min(len(toks), pos + 1 + window)
    out["left_tokens"]  = [_as_str(t) for t in toks[L:pos]]
    out["chosen_token"] = _as_str(toks[pos]) if pos < len(toks) else None
    out["right_tokens"] = [_as_str(t) for t in toks[pos+1:R]]

    out["chosen_token_logprob"] = float(tlps[pos]) if (pos is not None and pos < len(tlps) and isinstance(tlps[pos], (int, float))) else None

    top_at = tops[pos] if (pos is not None and pos < len(tops)) else []
    top_dump = []
    for itm in (top_at or [])[:max_top]:
        tok = _as_str(itm.get("token"))
        lp = itm.get("logprob")
        top_dump.append({"token": tok, "logprob": float(lp) if isinstance(lp, (int, float)) else None})
    out["top_logprobs_at_pos"] = top_dump

    out["reconstructed_anchor_slice"] = render_with_anchor_mark(meta_logprobs, pos, window=0)
    return out


__all__ = [
    "label_probs_from_logprobs_anchored",
    "label_logmasses_from_logprobs_anchored",
    "label_probs_from_logmasses",
    "predicted_label_from_logmasses",
    "complete_label_logmasses",
    "prob_of_letter",
    "labels_seen_count",
    "select_final_anchored_position",
    "build_label_masses",
    "canonical_label",
    "softmax_from_logps",
    "softmax_from_logps_tau",
    # debug helpers
    "reconstruct_text",
    "render_with_anchor_mark",
    "anchor_debug",
]
