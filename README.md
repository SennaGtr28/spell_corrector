Spell Corrector

A high-quality, efficient spell corrector for non-English words written in Latin script (e.g., Hindi/Marathi/kannada transliterations).  
Implements normalization, phonetic grouping, SymSpell-style indexing, and fast Levenshtein scoring for robust correction of transliterated names and terms.

## Features

- **Transliteration-aware normalization** (handles aa/au/ee/oo, duplicate vowels, collapse repeats)
- **Phonetic key** (consonant skeleton) for cheap phonetic grouping
- **SymSpell-style deletes index** for fast candidate generation
- **Fast, memory-optimized Levenshtein** for scoring and ranking
- **Streaming I/O** for large files
- **CLI** with configurable parameters
- **Optional evaluation** with ground truth file
- **Accuracy and efficiency reporting**

## File Structure

- [`spell_corrector_best.py`](spell_corrector_best.py): Main spell corrector script
- `reference.txt`: Reference dictionary (one correct word per line)
- `errors.txt`: List of misspelled words (one per line)
- `gold_map_mixed.txt`: (Optional) Gold mapping file for evaluation (`error<TAB>correct`)
- `corrected_output.tsv`: Output file (generated)
- `requirements.txt`: Python dependencies

## Usage

### 1. Install Requirements

```sh
pip install -r requirements.txt
```

### 2. Run Spell Correction

Basic usage:

```sh
python spell_corrector_best.py \
  -r reference.txt \
  -e errors.txt \
  -o corrected_output.tsv
```

#### Optional Arguments

- `--max-edit N` : Maximum allowed Levenshtein edit distance (default: 2)
- `--topk K` : Return top-K suggestions (default: 1)
- `--confidence X` : Confidence threshold (0..1, default: 0.0)
- `--gold gold_map_mixed.txt` : Evaluate against gold mapping file

Example with evaluation:

```sh
python spell_corrector_best.py \
  -r reference.txt \
  -e errors.txt \
  -o corrected_output.tsv \
  --gold gold_map_mixed.txt
```

### 3. Output

The output file (`corrected_output.tsv`) will have columns:

```
File_Error    Corrected    Score    Distance
```

- **File_Error**: Original error word
- **Corrected**: Top suggestion
- **Score**: Similarity score (1.0 = perfect match)
- **Distance**: Levenshtein edit distance

## Evaluation

If a gold mapping file is provided, the script reports top-1 accuracy.  
Otherwise, it reports proxy accuracy (unchanged words assumed correct).

## Example

```
python spell_corrector_best.py -r reference.txt -e errors.txt -o corrected_output.tsv --gold gold_map_mixed.txt
```

## License

MIT
