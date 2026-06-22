"""Extract transcript text from WebDataset shards for KenLM training."""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path


def iter_transcripts(data_dir: Path):
    """Yield transcript strings from shard-*.tar files."""
    for shard_path in sorted(data_dir.glob("shard-*.tar")):
        with tarfile.open(shard_path) as shard:
            for member in shard:
                if not member.isfile() or not member.name.endswith(".text"):
                    continue
                extracted = shard.extractfile(member)
                if extracted is None:
                    continue
                text = extracted.read().decode("utf-8").strip()
                if text:
                    yield text


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract transcript text from WebDataset shards for KenLM."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/home/yanghoon/workspace/project/class/ASR/1h"),
        help="Directory containing shard-*.tar files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("lm/train_text.txt"),
        help="Output plain-text transcript file.",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.output.open("w", encoding="utf-8") as output_file:
        for transcript in iter_transcripts(args.data_dir):
            output_file.write(transcript.lower() + "\n")
            count += 1

    print(f"Wrote {count} transcripts to {args.output}")
    print("Example KenLM commands:")
    print(f"  lmplz -o 4 < {args.output} > {args.output.with_suffix('.arpa')}")
    print(
        "  build_binary "
        f"{args.output.with_suffix('.arpa')} {args.output.with_suffix('.bin')}"
    )


if __name__ == "__main__":
    main()
