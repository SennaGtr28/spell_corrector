import argparse
import re
import unicodedata
import time
from rapidfuzz import process, fuzz
import pandas as pd


# -------------------------------
# Text Normalization
# -------------------------------
def normalize_text(text: str) -> str:
    text = text.lower()
    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r"[^a-z]", "", text)  # keep only English alphabets
    # vowel normalization
    text = re.sub(r"aa+", "a", text)
    text = re.sub(r"ee+", "i", text)
    text = re.sub(r"oo+", "u", text)
    text = re.sub(r"([a-z])\1+", r"\1", text)
    return text


# -------------------------------
# Load Dictionary
# -------------------------------
def load_reference_dict(ref_file):
    ref_words = []
    norm_index = {}
    with open(ref_file, "r", encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if not w:
                continue
            ref_words.append(w)
            norm = normalize_text(w)
            norm_index.setdefault(norm, set()).add(w)
    return ref_words, norm_index


# -------------------------------
# Spell Correction
# -------------------------------
def correct_word(word, ref_words, norm_index, max_edit=2, topk=1, confidence=0.0):
    if not word.strip():
        return word, word, 0, 0

    norm = normalize_text(word)

    # Exact normalized match
    if norm in norm_index:
        return word, list(norm_index[norm])[0], 100, 0

    # Fuzzy match
    candidates = process.extract(
        norm,
        ref_words,
        scorer=fuzz.WRatio,
        limit=topk
    )

    if not candidates:
        return word, word, 0, 0

    best_match, score, _ = candidates[0]

    if score < confidence * 100:
        return word, word, score, 0

    return word, best_match, score, 0


# -------------------------------
# Evaluate Accuracy
# -------------------------------
def evaluate_accuracy(pred_file, gold_file):
    pred_df = pd.read_csv(pred_file, sep="\t")
    gold_df = pd.read_csv(gold_file, sep="\t", header=None, names=["File_Error", "Gold"])

    merged = pd.merge(pred_df, gold_df, on="File_Error", how="inner")

    correct = (merged["Corrected"].str.lower() == merged["Gold"].str.lower()).sum()
    total = len(merged)

    accuracy = correct / total * 100 if total > 0 else 0
    print(f"\n[+] Evaluation Results:")
    print(f"    Total samples: {total}")
    print(f"    Correct predictions: {correct}")
    print(f"    Accuracy: {accuracy:.2f}%")


# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auto Spell Correction for Non-English Words in English Script")
    parser.add_argument("-r", "--reference", required=True, help="Reference dictionary file")
    parser.add_argument("-e", "--errors", required=True, help="Errors file")
    parser.add_argument("-o", "--out", required=True, help="Corrected output file")
    parser.add_argument("--max-edit", type=int, default=2, help="Maximum edit distance")
    parser.add_argument("--topk", type=int, default=1, help="Top-k candidates to consider")
    parser.add_argument("--confidence", type=float, default=0.0, help="Minimum confidence (0-1)")
    parser.add_argument("-g", "--gold", type=str, help="Gold file for accuracy evaluation")

    args = parser.parse_args()

    print(f"[+] Loading reference dictionary from: {args.reference}")
    ref_words, norm_index = load_reference_dict(args.reference)
    print(f"[+] Dictionary loaded: {len(ref_words)} words. Index size: {len(norm_index)} normalized keys.")

    print(f"[+] Processing errors from: {args.errors}")
    start_time = time.time()

    results = []
    with open(args.errors, "r", encoding="utf-8") as f:
        for line in f:
            err = line.strip()
            if not err:
                continue
            orig, corr, score, dist = correct_word(
                err, ref_words, norm_index,
                max_edit=args.max_edit,
                topk=args.topk,
                confidence=args.confidence
            )
            results.append((orig, corr, score, dist))

    # Save output
    df = pd.DataFrame(results, columns=["File_Error", "Corrected", "Score", "Distance"])
    df.to_csv(args.out, sep="\t", index=False)
    print(f"[+] Corrections saved to: {args.out}")

    # Efficiency (time taken + speed)
    end_time = time.time()
    elapsed = end_time - start_time
    speed = len(results) / elapsed if elapsed > 0 else 0
    print(f"[+] Efficiency: Processed {len(results)} words in {elapsed:.2f} sec ({speed:.2f} words/sec)")

    # Evaluate if gold provided
    if args.gold:
        evaluate_accuracy(args.out, args.gold)
