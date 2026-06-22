"""Build a small ARPA n-gram language model without KenLM binaries.

This is a fallback for environments where `lmplz` and `build_binary` are not
installed. It writes a plain ARPA file that can be passed directly to
pyctcdecode as `--kenlm-model`.

For serious experiments, KenLM's `lmplz` with modified Kneser-Ney smoothing is
better. This script is intended to unblock the project pipeline.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path


def tokenize(line: str) -> list[str]:
    return [word for word in line.lower().strip().split() if word]


def collect_counts(text_path: Path, order: int) -> tuple[list[Counter], Counter]:
    counts = [Counter() for _ in range(order + 1)]
    context_counts = Counter()

    with text_path.open("r", encoding="utf-8") as input_file:
        for line in input_file:
            words = tokenize(line)
            if not words:
                continue
            sentence = ["<s>"] + words + ["</s>"]
            for n in range(1, order + 1):
                for start in range(0, len(sentence) - n + 1):
                    ngram = tuple(sentence[start:start + n])
                    counts[n][ngram] += 1
                    if n > 1:
                        context_counts[ngram[:-1]] += 1

    counts[1][("<unk>",)] += 1
    return counts, context_counts


def log10_probability(
    ngram: tuple[str, ...],
    count: int,
    counts: list[Counter],
    context_counts: Counter,
    vocab_size: int,
) -> float:
    n = len(ngram)
    if n == 1:
        total = sum(counts[1].values())
        return math.log10(count / total)

    context = ngram[:-1]
    denominator = context_counts[context] + vocab_size
    numerator = count + 1
    return math.log10(numerator / denominator)


def write_arpa(text_path: Path, output_path: Path, order: int) -> None:
    counts, context_counts = collect_counts(text_path, order)
    vocab_size = len(counts[1])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        output_file.write("\\data\\\n")
        for n in range(1, order + 1):
            output_file.write(f"ngram {n}={len(counts[n])}\n")

        for n in range(1, order + 1):
            output_file.write(f"\n\\{n}-grams:\n")
            for ngram, count in sorted(counts[n].items()):
                log_prob = log10_probability(
                    ngram,
                    count,
                    counts,
                    context_counts,
                    vocab_size,
                )
                words = " ".join(ngram)
                if n < order:
                    output_file.write(f"{log_prob:.7f}\t{words}\t0\n")
                else:
                    output_file.write(f"{log_prob:.7f}\t{words}\n")

        output_file.write("\n\\end\\\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a simple ARPA n-gram LM.")
    parser.add_argument("--text", type=Path, default=Path("lm/train_text.txt"))
    parser.add_argument("--output", type=Path, default=Path("lm/train_text.arpa"))
    parser.add_argument("--order", type=int, default=4)
    args = parser.parse_args()

    if args.order < 1:
        raise ValueError("--order must be at least 1")

    write_arpa(args.text, args.output, args.order)
    print(f"Wrote {args.order}-gram ARPA LM to {args.output}")
    print("Use it directly with:")
    print(f"  python consensus_asr.py --split test-clean --systems wav2vec_kenlm,rover --kenlm-model {args.output}")


if __name__ == "__main__":
    main()
