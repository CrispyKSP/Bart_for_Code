"""
Build the code training pair for main.py:

    Data_code/Input.txt    code with some characters replaced by <MASK>
    Data_code/Output.txt   the same code, clean

Each <MASK> stands for exactly ONE character, so the two files stay aligned
character-for-character (main.py checks this).

Where the code comes from
    --source hf      stream a Hugging Face dataset (default: codeparrot/codeparrot-clean,
                     ~5M Python files; only the first --max_files are read)
    --source folder  read source files from a local folder (your own repos)

Examples
    pip install numpy datasets
    python prepare_code_data.py --source hf --max_files 40000
    python prepare_code_data.py --source folder --folder ~/projects --exts .py .js .java

How the masking matches your first run
    If Data/Input.txt (the file you trained the 50k checkpoint on) is found, the
    mask rate and the average length of masked runs are measured from it and
    reused, so the code task looks like the task the model already knows.
    Override with --mask_rate / --mean_span.

Optional replay (--replay 0.1): mixes ~10% of your ORIGINAL text pairs into the
training part so the model does not forget what it already learned. The last
part of the file (the validation split in main.py) is code only.
"""

import argparse
import hashlib
import random
import re
from pathlib import Path

import numpy as np

MASK = "<MASK>"
PLACEHOLDER = 1              # control byte 0x01: never present in cleaned code
VAL_SHARE = 0.03             # code-only tail; main.py validates on the last 2%


# ----------------------------- cleaning -----------------------------

def clean_doc(text, min_chars, max_chars, max_line):
    """Return an ASCII-only, tab-free copy of the file, or None if unsuitable."""
    if MASK in text:
        return None
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    if not (min_chars <= len(text) <= max_chars):
        return None
    ascii_text = text.encode("ascii", errors="ignore").decode("ascii")
    if len(ascii_text) < 0.98 * len(text):          # mostly non-English / binary-ish
        return None
    # keep only printable ASCII and newline
    ascii_text = re.sub(r"[^\x20-\x7e\n]", "", ascii_text)
    lines = ascii_text.split("\n")
    if max(len(line) for line in lines) > max_line:  # minified or data blobs
        return None
    return ascii_text.rstrip() + "\n\n"


def iter_hf(dataset_name, split, field, seed):
    from datasets import load_dataset
    stream = load_dataset(dataset_name, split=split, streaming=True)
    stream = stream.shuffle(seed=seed, buffer_size=10_000)
    for row in stream:
        if field not in row:
            raise KeyError(f"Field '{field}' not in dataset. Available: {list(row.keys())}")
        yield row[field]


def iter_folder(folder, exts):
    for path in sorted(Path(folder).expanduser().rglob("*")):
        if path.is_file() and path.suffix.lower() in exts:
            try:
                yield path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue


# ----------------------------- masking -----------------------------

def corrupt(text, rate, mean_span, rng):
    """Return (input_text_with_<MASK>, clean_text). One <MASK> per masked character."""
    raw = np.frombuffer(text.encode("ascii"), dtype=np.uint8)
    n = len(raw)
    starts = np.flatnonzero(rng.random(n) < rate / mean_span)
    if mean_span > 1.0:
        lengths = rng.geometric(1.0 / mean_span, size=len(starts))
    else:
        lengths = np.ones(len(starts), dtype=np.int64)
    diff = np.zeros(n + 1, dtype=np.int32)
    np.add.at(diff, starts, 1)
    np.add.at(diff, np.minimum(starts + lengths, n), -1)
    masked = np.cumsum(diff[:n]) > 0
    corrupted = np.where(masked, PLACEHOLDER, raw).astype(np.uint8).tobytes().decode("ascii")
    return corrupted.replace(chr(PLACEHOLDER), MASK), text


# ----------------------------- old-data helpers -----------------------------

def find_file(folder, name):
    folder = Path(folder)
    if not folder.exists():
        return None
    for candidate in folder.iterdir():
        if candidate.name.lower() == name.lower():
            return candidate
    return None


def measure_mask_stats(input_path, sample_chars=50_000_000):
    """Mask rate and mean masked-run length of the original Input.txt."""
    with open(input_path, "r", encoding="utf-8") as file:
        text = file.read(sample_chars)
    n_masks = text.count(MASK)
    if n_masks == 0:
        return None
    n_chars = len(text) - n_masks * (len(MASK) - 1)
    runs = len(re.findall(r"(?:" + re.escape(MASK) + r")+", text))
    return n_masks / n_chars, n_masks / max(1, runs)


def load_replay_segments(folder, target_chars, segment_chars, rng):
    """Aligned (input, output) segments cut from the original pair, never splitting a <MASK>."""
    in_path = find_file(folder, "Input.txt")
    out_path = find_file(folder, "Output.txt")
    if in_path is None or out_path is None:
        print(f"[replay] Input.txt/Output.txt not found in '{folder}'. Skipping replay.")
        return []
    with open(in_path, "r", encoding="utf-8") as f:
        in_text = f.read()
    with open(out_path, "r", encoding="utf-8") as f:
        out_text = f.read()
    sentinel = next(chr(c) for c in range(0xE000, 0xF8FF)
                    if chr(c) not in in_text and chr(c) not in out_text)
    in_text = in_text.replace(MASK, sentinel)         # 1 mask -> 1 char, safe to slice
    if len(in_text) != len(out_text):
        print("[replay] Old Input/Output are not aligned. Skipping replay.")
        return []
    segments = []
    got = 0
    while got < target_chars and len(out_text) > segment_chars:
        begin = int(rng.integers(0, len(out_text) - segment_chars))
        seg_in = in_text[begin:begin + segment_chars].replace(sentinel, MASK)
        seg_out = out_text[begin:begin + segment_chars]
        segments.append((seg_in, seg_out))
        got += segment_chars
    return segments


# ----------------------------- main -----------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["hf", "folder"], default="hf")
    p.add_argument("--dataset", default="codeparrot/codeparrot-clean")
    p.add_argument("--split", default="train")
    p.add_argument("--field", default="content")
    p.add_argument("--folder", default=None)
    p.add_argument("--exts", nargs="+", default=[".py"])
    p.add_argument("--max_files", type=int, default=40_000, help="files kept after filtering")
    p.add_argument("--min_chars", type=int, default=300)
    p.add_argument("--max_chars", type=int, default=30_000)
    p.add_argument("--max_line", type=int, default=200)
    p.add_argument("--out_dir", default="Data_code")
    p.add_argument("--old_dir", default="Data", help="folder holding your original Input.txt/Output.txt")
    p.add_argument("--mask_rate", type=float, default=None)
    p.add_argument("--mean_span", type=float, default=None)
    p.add_argument("--replay", type=float, default=0.0,
                   help="fraction of the training text taken from your original data (e.g. 0.1)")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)

    # ---- mask settings: copy the original run unless told otherwise
    rate, span = args.mask_rate, args.mean_span
    old_input = find_file(args.old_dir, "Input.txt")
    if (rate is None or span is None) and old_input is not None:
        stats = measure_mask_stats(old_input)
        if stats:
            print(f"[mask] Measured from {old_input}: rate {stats[0]:.3f}, mean run {stats[1]:.2f}")
            rate = stats[0] if rate is None else rate
            span = stats[1] if span is None else span
    rate = 0.15 if rate is None else rate
    span = 1.0 if span is None else max(1.0, span)
    print(f"[mask] Using rate {rate:.3f}, mean masked-run length {span:.2f}")

    # ---- collect + clean + deduplicate
    if args.source == "hf":
        docs_iter = iter_hf(args.dataset, args.split, args.field, args.seed)
    else:
        if not args.folder:
            p.error("--folder is required with --source folder")
        docs_iter = iter_folder(args.folder, {e.lower() for e in args.exts})

    seen, docs, read = set(), [], 0
    for raw in docs_iter:
        read += 1
        doc = clean_doc(raw, args.min_chars, args.max_chars, args.max_line)
        if doc is None:
            continue
        digest = hashlib.md5(doc.encode("ascii")).digest()
        if digest in seen:
            continue
        seen.add(digest)
        docs.append(doc)
        if len(docs) % 5000 == 0:
            print(f"  kept {len(docs):,} files (read {read:,})")
        if len(docs) >= args.max_files:
            break
    if len(docs) < 20:
        raise SystemExit(f"Only {len(docs)} usable files found; need more data.")
    random.shuffle(docs)
    code_chars = sum(len(d) for d in docs)
    print(f"[data] {len(docs):,} files, {code_chars:,} characters (read {read:,} files)")

    # ---- split: code-only validation tail, shuffled training part
    est_total = code_chars / (1.0 - args.replay) if args.replay < 1 else code_chars
    val_docs, val_chars = [], 0
    while docs and val_chars < VAL_SHARE * est_total:
        d = docs.pop()
        val_docs.append(d)
        val_chars += len(d)
    train_docs = docs

    train_pairs = [corrupt(d, rate, span, rng) for d in train_docs]
    val_pairs = [corrupt(d, rate, span, rng) for d in val_docs]

    if args.replay > 0:
        train_code_chars = sum(len(d) for d in train_docs)
        want = int(train_code_chars * args.replay / (1.0 - args.replay))
        replay = load_replay_segments(args.old_dir, want, 4000, rng)
        print(f"[replay] Mixing in {len(replay):,} original-text segments")
        train_pairs += replay
    random.shuffle(train_pairs)

    # ---- write
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_out = 0
    with open(out_dir / "Input.txt", "w", encoding="utf-8", newline="") as fi, \
         open(out_dir / "Output.txt", "w", encoding="utf-8", newline="") as fo:
        for inp, out in train_pairs + val_pairs:
            fi.write(inp)
            fo.write(out)
            total_out += len(out)
    val_out = sum(len(o) for _, o in val_pairs)
    print(f"[done] Wrote {total_out:,} characters to {out_dir}/Input.txt and Output.txt")
    print(f"       code-only tail: {100 * val_out / total_out:.1f}% (main.py validates on the last 2%)")


if __name__ == "__main__":
    main()
