"""Generate ASR hypotheses and combine them with weighted ROVER.

This script is intentionally modular:

1. Generate Wav2Vec2 greedy, beam, and KenLM shallow-fusion hypotheses.
2. Generate Whisper small/base hypotheses.
3. Combine available hypotheses with a simple weighted ROVER implementation.
4. Report WER for each system and the consensus output.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import jiwer
import numpy as np
import torch
from transformers import AutoModelForCTC, AutoProcessor, pipeline

import sample_util


DEFAULT_DATA_ROOT = Path("/home/yanghoon/workspace/project/class/ASR")
DEFAULT_STEP_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = DEFAULT_STEP_DIR / "models" / "asr_stop_model_final" / "checkpoint-2000"
DEFAULT_OUTPUT_DIR = DEFAULT_STEP_DIR / "results" / "consensus_asr"

SYSTEM_WEIGHTS = {
    "wav2vec_greedy": 0.2,
    "wav2vec_beam": 0.3,
    "wav2vec_kenlm": 0.8,
    "whisper_small": 4.0,
    "whisper_base": 1.2,
}

ROVER_ANCHOR_PRIORITY = [
    "whisper_small",
    "whisper_base",
    "wav2vec_kenlm",
    "wav2vec_beam",
    "wav2vec_greedy",
]


@dataclass
class Record:
    utt_id: str
    ref: str
    audio: np.ndarray


def normalize_text(text: str) -> str:
    """Normalize ASR text for voting and WER evaluation."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_records(data_dir: Path, limit: int | None = None) -> list[Record]:
    """Load audio and reference text from the project WebDataset format."""
    records: list[Record] = []
    dataset = sample_util.make_dataset(data_dir, do_tokenization=False)

    for index, sample in enumerate(dataset):
        sample_key = sample.get("__key__")
        utt_id = str(sample_key) if sample_key else str(index)
        ref = normalize_text(str(sample["labels"]))
        audio = np.asarray(sample["input_values"], dtype=np.float32)
        records.append(Record(utt_id=utt_id, ref=ref, audio=audio))
        if limit is not None and len(records) >= limit:
            break

    return records


def save_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as input_file:
        return [json.loads(line) for line in input_file if line.strip()]


def labels_from_processor(processor: AutoProcessor) -> list[str]:
    """Return Wav2Vec2 CTC labels ordered by token id for pyctcdecode."""
    vocab = processor.tokenizer.get_vocab()
    labels = [""] * len(vocab)
    delimiter = getattr(processor.tokenizer, "word_delimiter_token", "|")
    pad_token = processor.tokenizer.pad_token
    unk_token = processor.tokenizer.unk_token
    bos_token = processor.tokenizer.bos_token
    eos_token = processor.tokenizer.eos_token

    for token, token_id in vocab.items():
        if token_id >= len(labels):
            continue
        if token == delimiter:
            labels[token_id] = " "
        elif token == pad_token:
            labels[token_id] = ""
        elif token == unk_token:
            labels[token_id] = "?"
        elif token == bos_token:
            labels[token_id] = "^"
        elif token == eos_token:
            labels[token_id] = "~"
        else:
            labels[token_id] = token.lower()

    return labels


def wav2vec_logits(
    records: list[Record],
    checkpoint: Path,
    device: torch.device,
) -> tuple[AutoProcessor, list[np.ndarray]]:
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCTC.from_pretrained(checkpoint, local_files_only=True)
    model.to(device)
    model.eval()

    logits_list: list[np.ndarray] = []
    with torch.no_grad():
        for record in records:
            inputs = processor(
                record.audio,
                sampling_rate=16000,
                return_tensors="pt",
                padding=True,
            )
            inputs = {key: value.to(device) for key, value in inputs.items()}
            logits = model(**inputs).logits[0].detach().cpu().numpy()
            logits_list.append(logits)

    return processor, logits_list


def decode_wav2vec_greedy(
    records: list[Record],
    processor: AutoProcessor,
    logits_list: list[np.ndarray],
) -> list[dict]:
    rows = []
    for record, logits in zip(records, logits_list):
        pred_ids = np.argmax(logits, axis=-1)
        hyp = processor.decode(pred_ids)
        rows.append(
            {
                "utt_id": record.utt_id,
                "ref": record.ref,
                "hyp": normalize_text(hyp),
                "system": "wav2vec_greedy",
            }
        )
    return rows


def load_unigrams_for_kenlm(kenlm_model: Path | None) -> list[str] | None:
    if kenlm_model is None:
        return None
    unigram_path = kenlm_model.parent / "unigrams.txt"
    if not unigram_path.exists():
        return None
    return [line.strip() for line in unigram_path.read_text().splitlines() if line.strip()]


def build_ctc_decoder(
    processor: AutoProcessor,
    kenlm_model: Path | None,
    alpha: float = 0.5,
    beta: float = 1.5,
):
    try:
        from pyctcdecode import build_ctcdecoder
    except ImportError as exc:
        raise RuntimeError(
            "pyctcdecode is required for beam search and KenLM shallow fusion. "
            "Install it with: pip install pyctcdecode"
        ) from exc

    labels = labels_from_processor(processor)
    if kenlm_model is None:
        return build_ctcdecoder(labels)
    return build_ctcdecoder(
        labels,
        kenlm_model_path=str(kenlm_model),
        unigrams=load_unigrams_for_kenlm(kenlm_model),
        alpha=alpha,
        beta=beta,
    )


def decode_wav2vec_beam(
    records: list[Record],
    processor: AutoProcessor,
    logits_list: list[np.ndarray],
    beam_width: int,
    kenlm_model: Path | None = None,
    kenlm_alpha: float = 0.4,
    kenlm_beta: float = 0.0,
) -> list[dict]:
    decoder = build_ctc_decoder(
        processor,
        kenlm_model,
        alpha=kenlm_alpha,
        beta=kenlm_beta,
    )
    system = "wav2vec_kenlm" if kenlm_model is not None else "wav2vec_beam"
    rows = []

    for record, logits in zip(records, logits_list):
        hyp = decoder.decode(logits, beam_width=beam_width)
        rows.append(
            {
                "utt_id": record.utt_id,
                "ref": record.ref,
                "hyp": normalize_text(hyp),
                "system": system,
            }
        )

    return rows


def decode_whisper(
    records: list[Record],
    model_name: str,
    system: str,
    device_index: int,
) -> list[dict]:
    asr = pipeline(
        "automatic-speech-recognition",
        model=model_name,
        device=device_index,
    )

    rows = []
    for record in records:
        result = asr({"array": record.audio, "sampling_rate": 16000})
        rows.append(
            {
                "utt_id": record.utt_id,
                "ref": record.ref,
                "hyp": normalize_text(result["text"]),
                "system": system,
            }
        )

    return rows


def align_to_base(base_words: list[str], hyp_words: list[str]):
    """Return edit alignment operations from base words to hypothesis words."""
    rows = len(base_words) + 1
    cols = len(hyp_words) + 1
    dp = [[0] * cols for _ in range(rows)]
    back = [[None] * cols for _ in range(rows)]

    for i in range(1, rows):
        dp[i][0] = i
        back[i][0] = "del"
    for j in range(1, cols):
        dp[0][j] = j
        back[0][j] = "ins"

    for i in range(1, rows):
        for j in range(1, cols):
            sub_cost = 0 if base_words[i - 1] == hyp_words[j - 1] else 1
            choices = [
                (dp[i - 1][j - 1] + sub_cost, "match" if sub_cost == 0 else "sub"),
                (dp[i - 1][j] + 1, "del"),
                (dp[i][j - 1] + 1, "ins"),
            ]
            dp[i][j], back[i][j] = min(choices, key=lambda item: item[0])

    ops = []
    i, j = len(base_words), len(hyp_words)
    while i > 0 or j > 0:
        op = back[i][j]
        if op in {"match", "sub"}:
            ops.append((op, i - 1, hyp_words[j - 1]))
            i -= 1
            j -= 1
        elif op == "del":
            ops.append(("del", i - 1, None))
            i -= 1
        elif op == "ins":
            ops.append(("ins", i, hyp_words[j - 1]))
            j -= 1
        else:
            raise RuntimeError("Invalid alignment state")

    ops.reverse()
    return ops


def rover(
    hypotheses: dict[str, str],
    weights: dict[str, float],
    insertion_threshold: float = 0.45,
    anchor: str | None = None,
) -> str:
    """Combine one utterance's hypotheses using a base-aligned weighted ROVER."""
    available = [(name, hyp) for name, hyp in hypotheses.items() if hyp.strip()]
    if not available:
        return ""

    if anchor is not None and anchor in hypotheses and hypotheses[anchor].strip():
        base_system = anchor
        base_hyp = hypotheses[anchor]
    else:
        base_system, base_hyp = max(
            available, key=lambda item: (weights.get(item[0], 1.0), len(item[1]))
        )
    base_words = base_hyp.split()
    total_weight = sum(weights.get(name, 1.0) for name, _ in available)

    slot_votes: list[Counter] = [Counter() for _ in base_words]
    insertion_votes: dict[int, Counter] = defaultdict(Counter)

    base_weight = weights.get(base_system, 1.0)
    for i, word in enumerate(base_words):
        slot_votes[i][word] += base_weight

    for system, hyp in available:
        if system == base_system:
            continue
        weight = weights.get(system, 1.0)
        hyp_words = hyp.split()
        for op, index, word in align_to_base(base_words, hyp_words):
            if op == "ins" and word is not None:
                insertion_votes[index][word] += weight
            elif op == "del":
                slot_votes[index]["<eps>"] += weight
            elif word is not None:
                slot_votes[index][word] += weight

    output_words: list[str] = []
    min_insert_score = total_weight * insertion_threshold

    for index, votes in enumerate(slot_votes):
        if insertion_votes[index]:
            word, score = insertion_votes[index].most_common(1)[0]
            if score >= min_insert_score:
                output_words.append(word)

        word, _ = votes.most_common(1)[0]
        if word != "<eps>":
            output_words.append(word)

    if insertion_votes[len(base_words)]:
        word, score = insertion_votes[len(base_words)].most_common(1)[0]
        if score >= min_insert_score:
            output_words.append(word)

    return " ".join(output_words)


def select_rover_anchor(hypotheses: dict[str, str], requested_anchor: str) -> str | None:
    if requested_anchor != "auto":
        return requested_anchor if requested_anchor in hypotheses else None
    for system in ROVER_ANCHOR_PRIORITY:
        if system in hypotheses and hypotheses[system].strip():
            return system
    return None


def combine_with_rover(
    system_rows: dict[str, list[dict]],
    requested_anchor: str = "auto",
) -> list[dict]:
    """Combine per-system JSON rows into one consensus row per utterance."""
    by_utt: dict[str, dict[str, dict]] = defaultdict(dict)
    refs: dict[str, str] = {}

    for system, rows in system_rows.items():
        for row in rows:
            by_utt[row["utt_id"]][system] = row
            refs[row["utt_id"]] = row["ref"]

    combined = []
    for utt_id in sorted(by_utt):
        hypotheses = {
            system: row["hyp"]
            for system, row in by_utt[utt_id].items()
            if system in SYSTEM_WEIGHTS
        }
        anchor = select_rover_anchor(hypotheses, requested_anchor)
        hyp = rover(hypotheses, SYSTEM_WEIGHTS, anchor=anchor)
        combined.append(
            {
                "utt_id": utt_id,
                "ref": refs[utt_id],
                "hyp": hyp,
                "system": "weighted_rover",
                "sources": sorted(hypotheses),
                "anchor": anchor,
            }
        )

    return combined


def best_single_candidate(row_by_system: dict[str, dict], ref: str) -> tuple[str, str]:
    best_system = ""
    best_hyp = ""
    best_error = float("inf")
    for system, row in row_by_system.items():
        if system not in SYSTEM_WEIGHTS:
            continue
        hyp = row["hyp"]
        error = jiwer.wer(ref, hyp)
        if error < best_error:
            best_error = error
            best_system = system
            best_hyp = hyp
    return best_system, best_hyp


def oracle_rows(system_rows: dict[str, list[dict]]) -> list[dict]:
    by_utt: dict[str, dict[str, dict]] = defaultdict(dict)
    refs: dict[str, str] = {}

    for system, rows in system_rows.items():
        for row in rows:
            if system not in SYSTEM_WEIGHTS:
                continue
            by_utt[row["utt_id"]][system] = row
            refs[row["utt_id"]] = row["ref"]

    rows = []
    for utt_id in sorted(by_utt):
        system, hyp = best_single_candidate(by_utt[utt_id], refs[utt_id])
        if not system:
            continue
        rows.append({
            "utt_id": utt_id,
            "ref": refs[utt_id],
            "hyp": hyp,
            "system": "oracle_best",
            "oracle_source": system,
        })
    return rows



def candidate_consensus_rows(
    system_rows: dict[str, list[dict]],
    agreement_weight: float = 0.8,
) -> list[dict]:
    by_utt: dict[str, dict[str, dict]] = defaultdict(dict)
    refs: dict[str, str] = {}

    for system, rows in system_rows.items():
        if system not in SYSTEM_WEIGHTS:
            continue
        for row in rows:
            by_utt[row["utt_id"]][system] = row
            refs[row["utt_id"]] = row["ref"]

    selected = []
    for utt_id in sorted(by_utt):
        candidates = by_utt[utt_id]
        best_system = ""
        best_hyp = ""
        best_score = -float("inf")

        for system, row in candidates.items():
            hyp = row["hyp"]
            prior = math.log(max(SYSTEM_WEIGHTS.get(system, 1.0), 1e-6))
            agreement = 0.0
            total_weight = 0.0

            for other_system, other_row in candidates.items():
                if other_system == system:
                    continue
                weight = SYSTEM_WEIGHTS.get(other_system, 1.0)
                distance = jiwer.wer(hyp, other_row["hyp"])
                similarity = max(0.0, 1.0 - distance)
                agreement += weight * similarity
                total_weight += weight

            if total_weight > 0:
                agreement /= total_weight

            score = prior + agreement_weight * agreement
            if score > best_score:
                best_score = score
                best_system = system
                best_hyp = hyp

        if best_system:
            selected.append({
                "utt_id": utt_id,
                "ref": refs[utt_id],
                "hyp": best_hyp,
                "system": "consensus_rerank",
                "selected_source": best_system,
                "score": best_score,
            })

    return selected

def report_wer(name: str, rows: list[dict]) -> float:
    refs = [row["ref"] for row in rows]
    hyps = [row["hyp"] for row in rows]
    score = jiwer.wer(refs, hyps)
    print(f"{name:18s} WER={score:.4f} N={len(rows)}")
    return score


def parse_systems(value: str) -> set[str]:
    if value == "all":
        return set(SYSTEM_WEIGHTS) | {"rover"}
    return {item.strip() for item in value.split(",") if item.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Consensus ASR inference pipeline.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split", default="test-clean", choices=["test-clean", "test-other"])
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--kenlm-model", type=Path, default=None)
    parser.add_argument("--kenlm-alpha", type=float, default=0.4)
    parser.add_argument("--kenlm-beta", type=float, default=0.0)
    parser.add_argument("--beam-width", type=int, default=100)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--systems",
        default="all",
        help=(
            "Comma-separated systems: wav2vec_greedy,wav2vec_beam,"
            "wav2vec_kenlm,whisper_small,whisper_base,rover or all."
        ),
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device for Wav2Vec2. Whisper uses the same CUDA availability decision.",
    )
    parser.add_argument(
        "--rover-anchor",
        default="auto",
        choices=["auto", "whisper_small", "whisper_base", "wav2vec_kenlm", "wav2vec_beam", "wav2vec_greedy"],
        help="Base hypothesis for weighted ROVER. Auto prefers Whisper small when available.",
    )
    parser.add_argument(
        "--no-oracle",
        action="store_true",
        help="Do not report oracle-best WER across generated candidate systems.",
    )
    args = parser.parse_args()

    selected = parse_systems(args.systems)
    split_dir = args.data_root / args.split
    args.output_dir.mkdir(parents=True, exist_ok=True)

    use_cuda = torch.cuda.is_available() if args.device == "auto" else args.device == "cuda"
    device = torch.device("cuda" if use_cuda else "cpu")
    whisper_device = 0 if use_cuda else -1

    print(f"Loading {args.split} from {split_dir}")
    records = load_records(split_dir, args.limit)
    print(f"Loaded {len(records)} utterances")

    system_rows: dict[str, list[dict]] = {}

    needs_wav2vec = bool(
        selected & {"wav2vec_greedy", "wav2vec_beam", "wav2vec_kenlm"}
    )
    if needs_wav2vec:
        processor, logits_list = wav2vec_logits(records, args.checkpoint, device)

        if "wav2vec_greedy" in selected:
            rows = decode_wav2vec_greedy(records, processor, logits_list)
            system_rows["wav2vec_greedy"] = rows
            save_jsonl(args.output_dir / f"{args.split}_wav2vec_greedy.jsonl", rows)

        if "wav2vec_beam" in selected:
            rows = decode_wav2vec_beam(
                records,
                processor,
                logits_list,
                args.beam_width,
            )
            system_rows["wav2vec_beam"] = rows
            save_jsonl(args.output_dir / f"{args.split}_wav2vec_beam.jsonl", rows)

        if "wav2vec_kenlm" in selected:
            if args.kenlm_model is None:
                raise ValueError("--kenlm-model is required for wav2vec_kenlm")
            rows = decode_wav2vec_beam(
                records,
                processor,
                logits_list,
                args.beam_width,
                args.kenlm_model,
                args.kenlm_alpha,
                args.kenlm_beta,
            )
            system_rows["wav2vec_kenlm"] = rows
            save_jsonl(args.output_dir / f"{args.split}_wav2vec_kenlm.jsonl", rows)

    if "whisper_small" in selected:
        rows = decode_whisper(records, "openai/whisper-small", "whisper_small", whisper_device)
        system_rows["whisper_small"] = rows
        save_jsonl(args.output_dir / f"{args.split}_whisper_small.jsonl", rows)

    if "whisper_base" in selected:
        rows = decode_whisper(records, "openai/whisper-base", "whisper_base", whisper_device)
        system_rows["whisper_base"] = rows
        save_jsonl(args.output_dir / f"{args.split}_whisper_base.jsonl", rows)

    if "rover" in selected:
        for system in SYSTEM_WEIGHTS:
            if system in system_rows:
                continue
            path = args.output_dir / f"{args.split}_{system}.jsonl"
            if path.exists():
                system_rows[system] = load_jsonl(path)

        rows = combine_with_rover(system_rows, requested_anchor=args.rover_anchor)
        system_rows["weighted_rover"] = rows
        save_jsonl(args.output_dir / f"{args.split}_weighted_rover.jsonl", rows)

        rows = candidate_consensus_rows(system_rows)
        if rows:
            system_rows["consensus_rerank"] = rows
            save_jsonl(args.output_dir / f"{args.split}_consensus_rerank.jsonl", rows)

    if not args.no_oracle:
        rows = oracle_rows(system_rows)
        if rows:
            system_rows["oracle_best"] = rows
            save_jsonl(args.output_dir / f"{args.split}_oracle_best.jsonl", rows)

    metrics = {}
    for system, rows in system_rows.items():
        if not rows:
            continue
        metrics[system] = report_wer(system, rows)

    if metrics:
        metrics_path = args.output_dir / f"{args.split}_metrics.json"
        with metrics_path.open("w", encoding="utf-8") as output_file:
            json.dump(metrics, output_file, indent=2)


if __name__ == "__main__":
    main()
