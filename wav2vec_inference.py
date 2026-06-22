# pylint: disable=import-error, no-member
from __future__ import (absolute_import, division, print_function,
                         unicode_literals)

__author__ = "Chanwoo Kim(chanwcom@gmail.com)"

# Standard imports
from pathlib import Path

# Third-party imports
from transformers import pipeline

# Custom imports
import sample_util

db_top_dir = Path("/home/yanghoon/workspace/project/class/ASR")

test_clean_top_dir = db_top_dir / "test-clean"
test_other_top_dir = db_top_dir / "test-other"

test_clean_dataset = sample_util.make_dataset(test_clean_top_dir, False)
test_other_dataset = sample_util.make_dataset(test_other_top_dir, False)

# transcriber = pipeline(
#     "automatic-speech-recognition",
#     model=str(Path(__file__).resolve().parent / "models" / "asr_stop_model_final" / "checkpoint-2000")
# )

transcriber = pipeline(
    "automatic-speech-recognition",
    model=str(Path(__file__).resolve().parent / "models" / "asr_wav2vec2_aug_freeze" / "checkpoint-800")
)

# Function to write REF/HYP pairs to a file
def write_results(dataset, transcriber, output_file):
    with open(output_file, "w", encoding="utf-8") as f:
        for data in dataset:
            ref = data["labels"]
            hyp = transcriber(data["input_values"])["text"]
            f.write(f"REF: {ref}\n")
            f.write(f"HYP: {hyp}\n\n")  # double newline for readability

# Write test_clean_dataset
write_results(test_clean_dataset, transcriber, "test_clean_result.txt")

# Write test_other_dataset
write_results(test_other_dataset, transcriber, "test_other_result.txt")
