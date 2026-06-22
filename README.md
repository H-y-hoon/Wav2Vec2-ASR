# Wav2Vec2 ASR Decoding Improvement

This repository reports the final project result for improving a fine-tuned
Wav2Vec2 ASR system without additional acoustic-model training. The main
experiment compares CTC greedy decoding, CTC beam search, and KenLM shallow
fusion. The final reported scores are from the project presentation.

## Final Performance

| Split | Greedy | Beam | Beam + KenLM | Ensemble |
| --- | ---: | ---: | ---: | ---: |
| LibriSpeech test-clean | 0.2099 | 0.2090 | 0.1878 | 0.1856 |
| LibriSpeech test-other | 0.3071 | 0.3061 | 0.2722 | 0.2722 |

KenLM shallow fusion reduced WER by 10.5% relative on `test-clean` and 11.4%
relative on `test-other` compared with greedy decoding. Beam search alone gave
only a small improvement, so most of the gain came from adding external
language-model scores during decoding.

## Method Summary

```text
audio -> fine-tuned Wav2Vec2 -> CTC logits -> decoder -> transcript -> WER
```

The final setting used:

- checkpoint: `models/asr_stop_model_final/checkpoint-2000`
- decoder: `pyctcdecode`
- KenLM text: transcript text from the `1h` train split
- n-gram order: 4
- beam width: 100
- KenLM shallow-fusion parameters: `alpha=0.5`, `beta=1.5`
- Wav2Vec2 ensemble weights: greedy `0.2`, beam `0.3`, KenLM `0.8`

## Dependencies

Python 3.10 and a CUDA-capable GPU are recommended. Install the Python packages:

```bash
pip install torch torchaudio transformers evaluate jiwer numpy webdataset pyctcdecode kenlm
```

KenLM command-line tools are also required for language-model training:

```bash
lmplz --help
build_binary --help
```

If those commands are unavailable, build KenLM from
`https://github.com/kpu/kenlm` and add its `build/bin` directory to `PATH`.

## Required Local Files

Large datasets and model checkpoints are not suitable for normal GitHub
tracking. Place them locally before running full reproduction:

```text
/path/to/ASR_DATA_ROOT/
  1h/shard-*.tar
  test-clean/shard-*.tar
  test-other/shard-*.tar

/path/to/Wav2Vec2-ASR/
  models/asr_stop_model_final/checkpoint-2000/
```

The code was run with locally cached Hugging Face Wav2Vec2 files because
`local_files_only=True` is used in the scripts.

## Reproduce the Final Decoding Runs

From the repository root, first build the KenLM training text and 4-gram model:

```bash
python lm/build_kenlm_text.py \
  --data-dir /path/to/ASR_DATA_ROOT/1h \
  --output lm/train_text.txt

lmplz -o 4 < lm/train_text.txt > lm/train_text.arpa
build_binary lm/train_text.arpa lm/train_text.bin
```

Run a five-utterance smoke test before the full split:

```bash
python consensus_asr.py \
  --data-root /path/to/ASR_DATA_ROOT \
  --split test-clean \
  --checkpoint models/asr_stop_model_final/checkpoint-2000 \
  --systems wav2vec_greedy,wav2vec_beam,wav2vec_kenlm,rover \
  --kenlm-model lm/train_text.bin \
  --kenlm-alpha 0.5 \
  --kenlm-beta 1.5 \
  --beam-width 100 \
  --limit 5
```

Then run the full evaluations:

```bash
python consensus_asr.py \
  --data-root /path/to/ASR_DATA_ROOT \
  --split test-clean \
  --checkpoint models/asr_stop_model_final/checkpoint-2000 \
  --systems wav2vec_greedy,wav2vec_beam,wav2vec_kenlm,rover \
  --kenlm-model lm/train_text.bin \
  --kenlm-alpha 0.5 \
  --kenlm-beta 1.5 \
  --beam-width 100 \
  --output-dir results/final_test_clean

python consensus_asr.py \
  --data-root /path/to/ASR_DATA_ROOT \
  --split test-other \
  --checkpoint models/asr_stop_model_final/checkpoint-2000 \
  --systems wav2vec_greedy,wav2vec_beam,wav2vec_kenlm,rover \
  --kenlm-model lm/train_text.bin \
  --kenlm-alpha 0.5 \
  --kenlm-beta 1.5 \
  --beam-width 100 \
  --output-dir results/final_test_other
```

Each run writes JSONL hypotheses and WER metrics under the selected output
directory.

## Repository Layout

```text
consensus_asr.py              # greedy, beam, KenLM, and weighted voting
wav2vec_finetuning.py         # Wav2Vec2 fine-tuning script
wav2vec_inference.py          # baseline inference helper
sample_util.py                # WebDataset loading and preprocessing
lm/build_kenlm_text.py        # transcript extraction for KenLM
results/                      # saved hypothesis and metric artifacts
```
