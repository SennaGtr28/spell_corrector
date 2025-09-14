#!/usr/bin/env python3
"""
spell_corrector_best.py

High-quality, efficient transliteration-aware spell corrector for
non-English words written in Latin script (e.g., Hindi/Marathi transliterations).

Features:
- Normalization tuned for transliteration (aa/au/ee/oo, duplicate vowels, collapse repeats).
- Consonant-skeleton phonetic key for cheap phonetic grouping.
- SymSpell-style deletes index for fast candidate generation.
- Fast Levenshtein (memory-optimized) for scoring and ranking.
- Streaming I/O for large files, CLI, optional evaluation with ground truth file.
- Configurable max_edit_distance, top_k suggestions, and confidence threshold.
- Reports accuracy (gold-based if provided, otherwise proxy) and efficiency in terminal.

Author: Assistant (GPT)
"""

from collections import defaultdict
import argparse
import re
import sys
import time
from typing import List, Tuple, Dict, Iterable

# ------------------------
# Utilities & Normalizer
# ------------------------

_VOWELS = "aeiou"
_ALPHA_RE = re.compile(r"[^a-z]")

def normalize_word(word: str) -> Tuple[str, str]:
    """
    Normalize a word for matching:
    - lowercase
    - remove non-letters
    - collapse long repeated characters (3+ -> 2)
    - simple transliteration normalizations (aa->a, ee->i, oo->u, au->a)
    - return (normalized, consonant_skeleton)
    """
    if not word:
        return "", ""
    w = word.strip().lower()
    w = _ALPHA_RE.sub("", w)
    # collapse long repeats e.g., coooool -> coool (limit repeats)
    w = re.sub(r"(.)\1{2,}", r"\1\1", w)
    # common transliteration normalizations
    w = w.replace("aa", "a")
    w = w.replace("ee", "i")
    w = w.replace("oo", "u")
    w = w.replace("ou", "u")
    w = w.replace("au", "a")
    w = w.replace("ph", "f")   # phonetic
    w = w.replace("kh", "k")
    w = w.replace("gh", "g")
    w = w.replace("dh", "d")
    # build consonant skeleton (cheap phonetic key)
    skeleton = re.sub(r"[aeiou]", "", w)
    if not skeleton:
        skeleton = w  # if it's all vowels, keep normalized itself
    return w, skeleton

# ------------------------
# Levenshtein (optimized)
# ------------------------

def levenshtein(a: str, b: str) -> int:
    """Compute Levenshtein distance between strings a and b (O(min(len(a),len(b)))."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            deletion = prev[j] + 1
            insertion = curr[j-1] + 1
            substitution = prev[j-1] + cost
            curr[j] = min(deletion, insertion, substitution)
        prev = curr
    return prev[lb]

# ------------------------
# SymSpell-like Index
# ------------------------

class SymSpellIndex:
    def __init__(self, max_edit_distance: int = 2):
        self.max_edit_distance = max_edit_distance
        self.norm_to_words: Dict[str, List[str]] = defaultdict(list)
        self.skel_to_words: Dict[str, List[str]] = defaultdict(list)
        self.deletes_map: Dict[str, set] = defaultdict(set)
        self.normalized_set: set = set()
    
    def add_word(self, word: str):
        norm, skel = normalize_word(word)
        if not norm:
            return
        self.norm_to_words[norm].append(word)
        self.skel_to_words[skel].append(word)
        if norm in self.normalized_set:
            return
        self.normalized_set.add(norm)
        for i in range(len(norm)):
            key = norm[:i] + norm[i+1:]
            self.deletes_map[key].add(norm)

    def build_from_iterable(self, words: Iterable[str]):
        for w in words:
            if w and w.strip():
                self.add_word(w.strip())

    def candidates(self, query: str) -> set:
        query_norm, query_skel = normalize_word(query)
        result = set()
        if not query_norm:
            return result
        if query_norm in self.norm_to_words:
            result.update(self.norm_to_words[query_norm])
            return result
        if query_skel in self.skel_to_words:
            result.update(self.skel_to_words[query_skel])
        for i in range(len(query_norm)):
            key = query_norm[:i] + query_norm[i+1:]
            if key in self.deletes_map:
                for near_norm in self.deletes_map[key]:
                    result.update(self.norm_to_words.get(near_norm, []))
        if query_norm in self.deletes_map:
            for near_norm in self.deletes_map[query_norm]:
                result.update(self.norm_to_words.get(near_norm, []))
        if not result and query_skel:
            for skel_key, words in self.skel_to_words.items():
                if skel_key.startswith(query_skel) or query_skel.startswith(skel_key):
                    result.update(words)
        return result

# ------------------------
# Ranker / Corrector
# ------------------------

class SpellCorrector:
    def __init__(self, index: SymSpellIndex, max_edit_distance: int = 2, top_k: int = 1, confidence_threshold: float = 0.0):
        self.index = index
        self.max_edit_distance = max_edit_distance
        self.top_k = top_k
        self.confidence_threshold = confidence_threshold

    def score_candidate(self, query: str, candidate: str) -> Tuple[int, float]:
        d = levenshtein(query.lower(), candidate.lower())
        max_len = max(1, len(query), len(candidate))
        score = 1.0 - (d / max_len)
        return d, score

    def correct(self, query: str) -> List[Tuple[str, int, float]]:
        if not query or not query.strip():
            return []
        candidates = self.index.candidates(query)
        scored = []
        for cand in candidates:
            d, score = self.score_candidate(query, cand)
            if d <= self.max_edit_distance:
                scored.append((cand, d, score))
        if not scored:
            qnorm, _ = normalize_word(query)
            for norm in list(self.index.normalized_set)[:5000]:
                if abs(len(norm) - len(qnorm)) > self.max_edit_distance:
                    continue
                for cand in self.index.norm_to_words.get(norm, []):
                    d, score = self.score_candidate(query, cand)
                    if d <= self.max_edit_distance:
                        scored.append((cand, d, score))
        if not scored:
            return [(query, max(len(query), 1), 0.0)]
        scored.sort(key=lambda x: (x[1], -x[2], len(x[0])))
        if self.confidence_threshold > 0.0:
            filtered = [s for s in scored if s[2] >= self.confidence_threshold]
            if filtered:
                scored = filtered
        return scored[:self.top_k]

# ------------------------
# I/O & CLI
# ------------------------

def stream_file_lines(path: str):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            yield line.rstrip("\n")

def load_reference_words(path: str) -> List[str]:
    return [line.strip() for line in stream_file_lines(path) if line.strip()]

def process_files(reference_path: str,
                  errors_path: str,
                  out_path: str,
                  max_edit_distance: int = 2,
                  top_k: int = 1,
                  confidence_threshold: float = 0.0,
                  evaluate_gold: str = None):
    t0 = time.time()
    index = SymSpellIndex(max_edit_distance=max_edit_distance)

    print(f"[+] Loading reference dictionary from: {reference_path}", file=sys.stderr)
    ref_words = load_reference_words(reference_path)
    for w in ref_words:
        index.add_word(w)
    print(f"[+] Dictionary loaded: {len(ref_words)} words. Index size: {len(index.normalized_set)} normalized keys.", file=sys.stderr)

    corrector = SpellCorrector(index, max_edit_distance=max_edit_distance, top_k=top_k, confidence_threshold=confidence_threshold)

    gold_map = {}
    if evaluate_gold:
        print(f"[+] Loading gold mapping from: {evaluate_gold}", file=sys.stderr)
        for line in stream_file_lines(evaluate_gold):
            parts = re.split(r"[\t,]+", line.strip())
            if len(parts) >= 2:
                gold_map[parts[0].strip()] = parts[1].strip()
        print(f"[+] Gold pairs loaded: {len(gold_map)}", file=sys.stderr)

    total, correct_count = 0, 0
    out_fh = open(out_path, "w", encoding="utf-8")
    out_fh.write("File_Error\tCorrected\tScore\tDistance\n")
    print(f"[+] Processing errors from: {errors_path}", file=sys.stderr)

    for line in stream_file_lines(errors_path):
        total += 1
        err = line.strip()
        if not err:
            continue
        suggestions = corrector.correct(err)
        cand_word, dist, score = suggestions[0]
        out_fh.write(f"{err}\t{cand_word}\t{score:.4f}\t{dist}\n")
        if gold_map:
            gold = gold_map.get(err)
            if gold and cand_word.lower() == gold.lower():
                correct_count += 1
        if total % 1000 == 0:
            print(f"[+] Processed {total} lines...", file=sys.stderr)
    out_fh.close()
    elapsed = time.time() - t0
    print(f"[+] Finished: processed {total} lines in {elapsed:.2f}s. Output: {out_path}", file=sys.stderr)

    # --- Accuracy & Efficiency ---
    if gold_map:
        accuracy = correct_count / total if total else 0.0
        print(f"[+] Evaluation accuracy (top-1) vs gold: {accuracy:.2%} ({correct_count}/{total})", file=sys.stderr)
    else:
        # Proxy accuracy: unchanged words assumed correct
        auto_correct_count = 0
        with open(out_path, "r", encoding="utf-8") as fh:
            next(fh)  # skip header
            for line in fh:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    err, corrected = parts[0].lower(), parts[1].lower()
                    if err == corrected:
                        auto_correct_count += 1
        proxy_acc = auto_correct_count / total if total else 0.0
        print(f"[+] Proxy Accuracy (identity match): {proxy_acc:.2%} ({auto_correct_count}/{total})", file=sys.stderr)

    throughput = total / elapsed if elapsed > 0 else 0
    print(f"[+] Efficiency: {throughput:.2f} words/sec", file=sys.stderr)

# ------------------------
# Main / CLI
# ------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Transliteration-aware spell corrector (fast + accurate).")
    p.add_argument("-r", "--reference", required=True, help="Reference dictionary file (one correct word per line).")
    p.add_argument("-e", "--errors", required=True, help="Errors file (one misspelled word per line).")
    p.add_argument("-o", "--out", required=True, help="Output TSV file path (File_Error <TAB> Corrected <TAB> Score <TAB> Distance).")
    p.add_argument("--max-edit", type=int, default=2, help="Max allowed Levenshtein edit distance (default: 2).")
    p.add_argument("--topk", type=int, default=1, help="Return top-k suggestions (default: 1).")
    p.add_argument("--confidence", type=float, default=0.0, help="Confidence threshold (0..1).")
    p.add_argument("--gold", help="Optional gold mapping file for evaluation (format: error<TAB>correct).")
    return p.parse_args()

def main():
    args = parse_args()
    process_files(
        reference_path=args.reference,
        errors_path=args.errors,
        out_path=args.out,
        max_edit_distance=args.max_edit,
        top_k=args.topk,
        confidence_threshold=args.confidence,
        evaluate_gold=args.gold
    )

if __name__ == "__main__":
    main()
