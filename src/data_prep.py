#!/usr/bin/env python3
"""Data preparation for EXP-01 (Fase 1 - Cold Staging).

Responsibilities:
- Generate 50,000 unique, deduplicated arithmetic expressions (+, -, *) and
  split them 80/20 into 40,000 train / 10,000 validation JSONL files with a
  character-level vocabulary covering the spec test prompts.
- Clean and split a Spanish public-domain Project Gutenberg corpus at document
  boundaries (~90/10), deduplicating paragraphs before the split and asserting
  zero paragraph SHA-256 overlap between train and validation.
- Fit a BPE tokenizer (vocab_size=4096) strictly on nl_train.txt.
- Write results/data_audit.json with counts, sizes, hashes and assertions.
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SEED = 42
PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
TEST_PROMPTS = ["45 + 12 =", "128 + 64 =", "9 * 7 ="]
NL_CANARY_PROMPTS = [
    "El cielo durante la tarde mostraba",
    "La teoría principal sostiene que",
    "El agua hierve a",
]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_arithmetic(n_total: int = 50000, seed: int = 42):
    """Return deterministic, unique, deduplicated train/val expression rows."""
    rng = random.Random(seed)
    seen = set()
    rows = []
    ops = ["+", "-", "*"]
    while len(rows) < n_total:
        op = rng.choice(ops)
        if op == "*":
            a = rng.randint(1, 99)
            b = rng.randint(1, 99)
            result = a * b
        else:
            a = rng.randint(1, 999)
            b = rng.randint(1, 999)
            if op == "-" and a < b:
                a, b = b, a
            result = a + b if op == "+" else a - b
        prompt = f"{a} {op} {b} ="
        target = str(result)
        full = f"{prompt} {target}"
        if full in seen:
            continue
        seen.add(full)
        rows.append({"prompt": prompt, "target": target, "full": full, "op": op})
    rng.shuffle(rows)
    n_train = int(round(n_total * 0.8))
    train = rows[:n_train]
    val = rows[n_train:]
    return train, val


class CharTokenizer:
    """Minimal character-level tokenizer backed by arithmetic_vocab.json."""

    def __init__(self, vocab_data):
        self.vocab_data = vocab_data
        self.vocab = dict(vocab_data["vocab"])
        self.id_to_token = list(vocab_data["id_to_token"])
        self.pad_id = int(self.vocab[PAD_TOKEN])
        self.bos_id = int(self.vocab[BOS_TOKEN])
        self.eos_id = int(self.vocab[EOS_TOKEN])
        self.unk_id = int(self.vocab[UNK_TOKEN])
        self.vocab_size = len(self.id_to_token)

    def encode(self, text: str):
        return [self.vocab.get(ch, self.unk_id) for ch in text]

    def decode(self, ids, skip_special: bool = True):
        specials = {self.pad_id, self.bos_id, self.eos_id, self.unk_id}
        out = []
        for i in ids:
            i = int(i)
            if skip_special and i in specials:
                continue
            if 0 <= i < len(self.id_to_token):
                out.append(self.id_to_token[i])
            else:
                out.append(UNK_TOKEN)
        return "".join(out)


class BPETokenizerAdapter:
    """Thin adapter around tokenizers.Tokenizer with the CharTokenizer API."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad_id = tokenizer.token_to_id(PAD_TOKEN)
        self.bos_id = tokenizer.token_to_id(BOS_TOKEN)
        self.eos_id = tokenizer.token_to_id(EOS_TOKEN)
        self.unk_id = tokenizer.token_to_id(UNK_TOKEN)
        self.vocab_size = tokenizer.get_vocab_size()

    def encode(self, text: str):
        return list(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def decode(self, ids, skip_special: bool = True):
        return self.tokenizer.decode(
            [int(i) for i in ids], skip_special_tokens=skip_special
        )


def load_tokenizer(domain: str, data_dir: Path):
    if domain == "arithmetic":
        with open(data_dir / "arithmetic_vocab.json", "r", encoding="utf-8") as f:
            vocab_data = json.load(f)
        return CharTokenizer(vocab_data)
    if domain == "nl":
        from tokenizers import Tokenizer

        path = data_dir / "bpe_nl_train_4096.json"
        return BPETokenizerAdapter(Tokenizer.from_file(str(path)))
    raise ValueError(f"Unknown domain: {domain}")


def tokenize_text_chunked(tokenizer, text: str, max_chars: int = 50000):
    """Tokenize long text in paragraph-aligned chunks to bound peak memory.

    Encoding a multi-megabyte text in a single tokenizers encode call retains
    large native Encoding buffers (~0.5 GB for 6 MB of Spanish text). Chunking
    at paragraph boundaries keeps peak RSS low; the same helper is used by
    data_prep, exp01_runner and evaluate so train/val/eval token streams match.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        return list(tokenizer.encode(text))
    ids = []
    buf = []
    size = 0
    for p in paragraphs:
        if buf and size + len(p) + 2 > max_chars:
            ids.extend(tokenizer.encode("\n\n".join(buf)))
            buf = []
            size = 0
        buf.append(p)
        size += len(p) + 2
    if buf:
        ids.extend(tokenizer.encode("\n\n".join(buf)))
    return ids


def encode_arithmetic_example(prompt: str, target: str, tokenizer: CharTokenizer):
    """Encode one arithmetic example with prompt-token loss masking.

    Input is tokens[:-1] (next-token targets are labels aligned at the same
    positions). Labels are -100 for every predicted token that belongs to the
    prompt (tokens[1:prompt_len]) and for padding; response tokens (separator
    space, answer digits and EOS) keep their token ids.
    """
    full = f"{prompt} {target}"
    tokens = tokenizer.encode(full) + [tokenizer.eos_id]
    prompt_len = len(tokenizer.encode(prompt))
    input_ids = tokens[:-1]
    labels = []
    for pos in range(1, len(tokens)):
        labels.append(tokens[pos] if pos >= prompt_len else -100)
    assert len(input_ids) == len(labels)
    return input_ids, labels, prompt_len


# ---------------------------------------------------------------------------
# Natural-language corpus handling
# ---------------------------------------------------------------------------

_DOC_OPEN_RE = re.compile(r"^\[\[DOC\s+([^\]]*?)\]\]\s*$", re.M)
_DOC_CLOSE_RE = re.compile(r"^\[\[/DOC\]\]\s*$", re.M)
_ATTR_RE = re.compile(r'(\w+)=(?:"([^"]*)"|([^\s\]]+))')
_GUTENBERG_START_RE = re.compile(
    r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK [^\n]*\*\*\*"
)
_GUTENBERG_END_RE = re.compile(
    r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK [^\n]*\*\*\*"
)


def parse_raw_documents(raw_text: str, default_id: str):
    """Parse [[DOC ...]] markers from nl_raw_es.txt, or treat file as one doc."""
    raw_text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    markers = list(_DOC_OPEN_RE.finditer(raw_text))
    docs = []
    if not markers:
        docs.append({"id": default_id, "title": default_id, "author": "", "source": "", "text": raw_text})
        return docs
    for match in markers:
        attrs = {
            key: (quoted if quoted != "" or not unquoted else unquoted)
            for key, quoted, unquoted in _ATTR_RE.findall(match.group(1))
        }
        doc_id = attrs.get("id", f"doc{len(docs):03d}")
        body_start = match.end()
        close = _DOC_CLOSE_RE.search(raw_text, body_start)
        body_end = close.start() if close else len(raw_text)
        body = raw_text[body_start:body_end]
        m_start = _GUTENBERG_START_RE.search(body)
        if m_start:
            body = body[m_start.end():]
        m_end = _GUTENBERG_END_RE.search(body)
        if m_end:
            body = body[: m_end.start()]
        docs.append(
            {
                "id": doc_id,
                "title": attrs.get("title", doc_id),
                "author": attrs.get("author", ""),
                "language": attrs.get("language", ""),
                "source": attrs.get("source", ""),
                "text": body,
            }
        )
    return docs


def clean_paragraphs(text: str):
    """Normalize whitespace and return non-empty paragraphs split on blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = []
    for block in re.split(r"\n\s*\n", text):
        p = re.sub(r"\s+", " ", block).strip()
        if p:
            paragraphs.append(p)
    return paragraphs


def select_val_documents(doc_infos, target_fraction=0.10):
    """Choose the document subset whose byte size is closest to target_fraction.

    Exhaustive subset search over document boundaries (small corpus). Ties break
    deterministically by subset size then sorted document ids.
    """
    n = len(doc_infos)
    total = sum(d["bytes"] for d in doc_infos)
    target = total * target_fraction
    best = None
    for mask in range(1, 1 << n):
        if mask == (1 << n) - 1:
            continue  # never put every document in val
        chosen = [doc_infos[i] for i in range(n) if (mask >> i) & 1]
        val_bytes = sum(d["bytes"] for d in chosen)
        key = (
            abs(val_bytes - target),
            len(chosen),
            tuple(sorted(d["id"] for d in chosen)),
        )
        if best is None or key < best[0]:
            best = (key, chosen, val_bytes)
    return best[1], best[2]


def build_nl_split(raw_path: Path, nl_val_fraction: float = 0.10):
    raw_text = raw_path.read_text(encoding="utf-8-sig", errors="replace")
    docs = parse_raw_documents(raw_text, raw_path.stem)

    # Clean and globally deduplicate paragraphs BEFORE the split (split hygiene).
    seen_hashes = set()
    duplicate_paragraphs_removed = 0
    cleaned_docs = []
    for doc in docs:
        paragraphs = clean_paragraphs(doc["text"])
        kept = []
        for p in paragraphs:
            h = sha256_text(p)
            if h in seen_hashes:
                duplicate_paragraphs_removed += 1
                continue
            seen_hashes.add(h)
            kept.append((p, h))
        body = "\n\n".join(p for p, _ in kept)
        cleaned_docs.append(
            {
                "id": doc["id"],
                "title": doc["title"],
                "author": doc["author"],
                "language": doc.get("language", ""),
                "source": doc["source"],
                "raw_bytes": len(doc["text"].encode("utf-8")),
                "bytes": len(body.encode("utf-8")),
                "paragraph_count": len(kept),
                "paragraphs": kept,
            }
        )

    val_docs, _ = select_val_documents(cleaned_docs, nl_val_fraction)
    val_ids = {d["id"] for d in val_docs}
    train_docs = [d for d in cleaned_docs if d["id"] not in val_ids]

    train_paras = []
    val_paras = []
    for d in train_docs:
        train_paras.extend(d["paragraphs"])
    for d in val_docs:
        val_paras.extend(d["paragraphs"])

    train_hashes = {h for _, h in train_paras}
    val_hashes = {h for _, h in val_paras}
    intersection = train_hashes & val_hashes
    if intersection:
        raise AssertionError(
            f"NL split hygiene failure: {len(intersection)} paragraph SHA-256 overlaps"
        )

    train_text = "\n\n".join(p for p, _ in train_paras) + "\n"
    val_text = "\n\n".join(p for p, _ in val_paras) + "\n"
    if not train_text.strip() or not val_text.strip():
        raise AssertionError("Empty NL train or validation split")

    meta = {
        "docs": cleaned_docs,
        "val_ids": sorted(val_ids),
        "train_ids": sorted(d["id"] for d in train_docs),
        "duplicate_paragraphs_removed": duplicate_paragraphs_removed,
        "train_paragraphs": len(train_paras),
        "val_paragraphs": len(val_paras),
        "train_hashes": train_hashes,
        "val_hashes": val_hashes,
        "train_text": train_text,
        "val_text": val_text,
    }
    return meta


def train_bpe_on_train(train_path: Path, output_path: Path, vocab_size: int = 4096):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train(files=[str(train_path)], trainer=trainer)
    tokenizer.save(str(output_path))
    return tokenizer


def main():
    parser = argparse.ArgumentParser(description="Prepare EXP-01 datasets")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--arith-n", type=int, default=50000)
    parser.add_argument("--nl-input", type=str, default="data/nl_raw_es.txt")
    parser.add_argument("--bpe-vocab", type=int, default=4096)
    parser.add_argument("--nl-val-fraction", type=float, default=0.10)
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "data"),
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "results"),
    )
    args = parser.parse_args()

    workspace = Path(__file__).resolve().parent.parent
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = workspace / data_dir
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = workspace / results_dir
    nl_input = Path(args.nl_input)
    if not nl_input.is_absolute():
        nl_input = workspace / nl_input
    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # ---- Arithmetic dataset ------------------------------------------------
    train_rows, val_rows = generate_arithmetic(args.arith_n, args.seed)
    train_full = {r["full"] for r in train_rows}
    val_full = {r["full"] for r in val_rows}
    train_prompts = {r["prompt"] for r in train_rows}
    val_prompts = {r["prompt"] for r in val_rows}
    if len(train_full) != len(train_rows) or len(val_full) != len(val_rows):
        raise AssertionError("Duplicate arithmetic expression detected")
    if train_full & val_full:
        raise AssertionError(f"Arithmetic train/val intersection: {len(train_full & val_full)}")
    if train_prompts & val_prompts:
        raise AssertionError("Arithmetic prompt train/val intersection")

    all_chars = sorted({ch for r in train_rows + val_rows for ch in r["full"]})
    vocab_list = SPECIAL_TOKENS + all_chars
    vocab = {tok: i for i, tok in enumerate(vocab_list)}
    char_vocab_data = {
        "type": "char",
        "special_tokens": {
            "pad": PAD_TOKEN,
            "bos": BOS_TOKEN,
            "eos": EOS_TOKEN,
            "unk": UNK_TOKEN,
        },
        "vocab": vocab,
        "id_to_token": vocab_list,
        "vocab_size": len(vocab_list),
        "max_seq_len": 128,
    }
    tokenizer = CharTokenizer(char_vocab_data)
    missing_chars = [
        ch
        for prompt in TEST_PROMPTS
        for ch in prompt
        if ch not in tokenizer.vocab
    ]
    if missing_chars:
        raise AssertionError(f"Test prompts use chars outside char vocab: {missing_chars}")

    max_input_len = 0
    for row in train_rows + val_rows:
        ids, labels, _ = encode_arithmetic_example(row["prompt"], row["target"], tokenizer)
        max_input_len = max(max_input_len, len(ids))
        assert len(ids) == len(labels)
        assert max(len(ids), len(labels)) <= 128

    train_path = data_dir / "arithmetic_train.jsonl"
    val_path = data_dir / "arithmetic_val.jsonl"
    vocab_path = data_dir / "arithmetic_vocab.json"
    with open(train_path, "w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(
                json.dumps(
                    {"prompt": row["prompt"], "target": row["target"], "op": row["op"]},
                    ensure_ascii=False,
                )
                + "\n"
            )
    with open(val_path, "w", encoding="utf-8") as f:
        for row in val_rows:
            f.write(
                json.dumps(
                    {"prompt": row["prompt"], "target": row["target"], "op": row["op"]},
                    ensure_ascii=False,
                )
                + "\n"
            )
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(char_vocab_data, f, ensure_ascii=False, indent=2)
        f.write("\n")

    # ---- Natural-language corpus split ------------------------------------
    nl_meta = build_nl_split(nl_input, args.nl_val_fraction)
    nl_train_path = data_dir / "nl_train.txt"
    nl_val_path = data_dir / "nl_val.txt"
    nl_train_path.write_text(nl_meta["train_text"], encoding="utf-8")
    nl_val_path.write_text(nl_meta["val_text"], encoding="utf-8")

    # Strict train/val text hygiene checks.
    if sha256_file(nl_train_path) == sha256_file(nl_val_path):
        raise AssertionError("NL train and val files are identical")
    train_norm_hashes = {sha256_text(p) for p in clean_paragraphs(nl_meta["train_text"])}
    val_norm_hashes = {sha256_text(p) for p in clean_paragraphs(nl_meta["val_text"])}
    para_overlap = train_norm_hashes & val_norm_hashes
    if para_overlap:
        raise AssertionError(f"NL paragraph overlap after writing: {len(para_overlap)}")

    canary_checks = {}
    train_lower = nl_meta["train_text"].lower()
    val_lower = nl_meta["val_text"].lower()
    for prompt in NL_CANARY_PROMPTS:
        p_low = prompt.lower()
        canary_checks[prompt] = {
            "in_train": p_low in train_lower,
            "in_val": p_low in val_lower,
        }

    # ---- Train-only BPE tokenizer ----------------------------------------
    bpe_path = data_dir / "bpe_nl_train_4096.json"
    try:
        bpe_tok = train_bpe_on_train(nl_train_path, bpe_path, args.bpe_vocab)
    except ImportError as exc:
        raise SystemExit(
            f"tokenizers library is required to fit BPE: {exc}"
        ) from exc
    adapter = BPETokenizerAdapter(bpe_tok)
    train_ids = tokenize_text_chunked(adapter, nl_meta["train_text"])
    val_ids = tokenize_text_chunked(adapter, nl_meta["val_text"])

    train_bytes = nl_train_path.stat().st_size
    val_bytes = nl_val_path.stat().st_size
    total_bytes = train_bytes + val_bytes
    nl_meta_clean = {
        "input_file": str(nl_input.relative_to(workspace)) if nl_input.is_relative_to(workspace) else str(nl_input),
        "source_documents": [
            {
                "id": d["id"],
                "title": d["title"],
                "author": d["author"],
                "language": d.get("language", ""),
                "source": d["source"],
                "raw_bytes": d["raw_bytes"],
                "cleaned_bytes": d["bytes"],
                "paragraph_count": d["paragraph_count"],
            }
            for d in nl_meta["docs"]
        ],
        "split_method": (
            "document-boundary split; exhaustive subset choice closest to 10% of "
            "cleaned bytes; paragraphs globally deduplicated before split"
        ),
        "total_bytes": total_bytes,
        "train_bytes": train_bytes,
        "val_bytes": val_bytes,
        "val_fraction": round(val_bytes / total_bytes, 6),
        "val_document_ids": nl_meta["val_ids"],
        "train_document_ids": nl_meta["train_ids"],
        "total_paragraphs": nl_meta["train_paragraphs"] + nl_meta["val_paragraphs"],
        "duplicate_paragraphs_removed": nl_meta["duplicate_paragraphs_removed"],
        "train_paragraphs": nl_meta["train_paragraphs"],
        "val_paragraphs": nl_meta["val_paragraphs"],
        "train_val_paragraph_sha256_intersection": 0,
        "train_para_sha_checked": len(train_norm_hashes),
        "val_para_sha_checked": len(val_norm_hashes),
        "train_sha256": sha256_file(nl_train_path),
        "val_sha256": sha256_file(nl_val_path),
        "files": {
            "train": str(nl_train_path.relative_to(workspace)),
            "val": str(nl_val_path.relative_to(workspace)),
        },
        "canary_prompts": canary_checks,
        "bpe": {
            "file": str(bpe_path.relative_to(workspace)),
            "vocab_size": adapter.vocab_size,
            "requested_vocab_size": args.bpe_vocab,
            "trained_on": str(nl_train_path.relative_to(workspace)),
            "special_tokens": SPECIAL_TOKENS,
            "train_tokens": len(train_ids),
            "val_tokens": len(val_ids),
            "train_bytes_per_token": round(train_bytes / max(1, len(train_ids)), 4),
            "val_bytes_per_token": round(val_bytes / max(1, len(val_ids)), 4),
        },
    }

    audit = {
        "experiment": "EXP-01",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "split_hygiene_verified": True,
        "arithmetic": {
            "total": len(train_rows) + len(val_rows),
            "train": len(train_rows),
            "val": len(val_rows),
            "train_unique_full": len(train_full),
            "val_unique_full": len(val_full),
            "train_unique_prompts": len(train_prompts),
            "val_unique_prompts": len(val_prompts),
            "train_val_full_intersection": len(train_full & val_full),
            "train_val_prompt_intersection": len(train_prompts & val_prompts),
            "op_counts_train": {
                op: sum(1 for r in train_rows if r["op"] == op) for op in ["+", "-", "*"]
            },
            "op_counts_val": {
                op: sum(1 for r in val_rows if r["op"] == op) for op in ["+", "-", "*"]
            },
            "vocab_size": len(vocab_list),
            "vocab": vocab_list,
            "test_prompts": TEST_PROMPTS,
            "test_prompts_covered_by_vocab": len(missing_chars) == 0,
            "max_input_len_tokens": max_input_len,
            "max_seq_len": 128,
            "files": {
                "train": str(train_path.relative_to(workspace)),
                "val": str(val_path.relative_to(workspace)),
                "vocab": str(vocab_path.relative_to(workspace)),
            },
            "train_bytes": train_path.stat().st_size,
            "val_bytes": val_path.stat().st_size,
            "train_sha256": sha256_file(train_path),
            "val_sha256": sha256_file(val_path),
        },
        "nl": nl_meta_clean,
    }

    audit_path = results_dir / "data_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
        f.write("\n")

    elapsed = time.time() - t0
    print("DATA PREP OK")
    print(f"arithmetic: train={len(train_rows)} val={len(val_rows)} vocab={len(vocab_list)} max_input_len={max_input_len}")
    print(f"nl: train_bytes={train_bytes} val_bytes={val_bytes} val_fraction={val_bytes/total_bytes:.4f}")
    print(f"nl val docs={nl_meta['val_ids']} duplicates_removed={nl_meta['duplicate_paragraphs_removed']}")
    print(f"bpe: vocab_size={adapter.vocab_size} train_tokens={len(train_ids)} val_tokens={len(val_ids)}")
    print(f"audit: {audit_path}")
    print(f"elapsed_sec: {elapsed:.2f}")


if __name__ == "__main__":
    main()
