# English → Punjabi Transformer from Scratch

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-Transformer-EE4C2C.svg)](https://pytorch.org)
[![CI](https://github.com/Rishy-09/English2PunjabiTranslator/actions/workflows/ci.yml/badge.svg)](https://github.com/Rishy-09/English2PunjabiTranslator/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A character-level encoder-decoder **Transformer implemented from scratch in PyTorch** for experimental English-to-Punjabi machine translation.

The project implements positional encoding, multi-head self-attention, encoder-decoder cross-attention, feed-forward networks, residual connections, layer normalization, masking, and autoregressive decoding without relying on `torch.nn.Transformer`.

> This is an educational/research prototype, not a production-quality translation system.

## Published Model

The flagship 6-layer checkpoint is published as a Kaggle Model:

**English → Punjabi Transformer from Scratch**

**DOI:** https://doi.org/10.34740/kaggle/m/797621

Published checkpoint:

```text
translator_engtopuj_epoch_2.pth
```

Verified architecture:

| Component               |           Value |
| ----------------------- | --------------: |
| Trainable parameters    |      44,338,820 |
| Encoder layers          |               6 |
| Decoder layers          |               6 |
| Model dimension         |             512 |
| Attention heads         |               8 |
| FFN dimension           |           2,048 |
| Maximum sequence length |             200 |
| English vocabulary      |  127 characters |
| Punjabi vocabulary      |  132 characters |
| Representation          | Character-level |
| Framework               |         PyTorch |

The serialized state dictionary contains 44,543,620 tensor elements because it also stores 204,800 non-trainable positional-encoding buffer elements.

## Architecture

The model follows the encoder-decoder Transformer design introduced in _Attention Is All You Need_.

### Encoder

Each encoder layer contains:

- multi-head self-attention
- residual connections
- layer normalization
- position-wise feed-forward network
- dropout

### Decoder

Each decoder layer contains:

- masked multi-head self-attention
- encoder-decoder cross-attention
- residual connections
- layer normalization
- position-wise feed-forward network
- dropout

Sinusoidal positional encodings provide sequence-position information.

## Training Data

The documented experiment combines approximately **150,000 English-Punjabi sentence pairs**:

- **OPUS-100 (en-pa):** 107,296 pairs
- **Samanantar (Punjabi):** 42,704 additional pairs

The mixture was intended to expose the model to both conversational and more formal parallel text.

The project does not redistribute these source corpora.

## Checkpoints

Two historical architectures are preserved in the repository.

### Flagship 6-layer model

```text
translator_engtopuj_epoch_2.pth
```

- 6 encoder layers
- 6 decoder layers
- 44,338,820 trainable parameters
- published as the canonical Kaggle Model
- represents the epoch-2 experimental checkpoint

### Historical 3-layer model

```text
translator_model.pth
```

- 3 encoder layers
- 3 decoder layers
- 22M-scale architecture
- retained as an earlier experimental artifact

The smaller model is historical and is not the canonical published model.

## Qualitative Results

The epoch-2 checkpoint can generate Punjabi-script sequences and demonstrates partial learning of vocabulary and sentence structure.

Examples from the published inference notebook include:

| English              | Model output                   |
| -------------------- | ------------------------------ |
| `Hello world`        | `ਹੈਲੋ ਸਿਰਲੇਖ`                  |
| `He is playing`      | `ਉਹ ਚਲ ਰਿਹਾ ਹੈ`                |
| `What is your name?` | `ਤੁਹਾਡੀ ਨਾਮ ਕੀ ਹੈ?`            |
| `I have 100 rupees`  | `ਮੈਂ 100 ਰੁਪਏ ਦੀ ਮਦਦ ਕੀਤੀ ਹਾਂ` |

These examples should **not** be interpreted as an accuracy benchmark. Some outputs are plausible while others lose semantic meaning or hallucinate unrelated phrases.

No held-out BLEU, chrF, COMET, or human-evaluation score was recorded for this early experiment.

## Repository Structure

```text
English2PunjabiTranslator/
├── translator/
│   ├── __init__.py
│   ├── model.py
│   ├── english_vocab.json
│   └── punjabi_vocab.json
│
├── notebooks/
│   └── training_experiment.ipynb
│
├── tests/
│   └── test_model.py
│
├── Translator_model_weights/
│   └── translator_model.pth
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── pyproject.toml
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Rishy-09/English2PunjabiTranslator.git
cd English2PunjabiTranslator
```

For the core model:

```bash
pip install -e .
```

For development:

```bash
pip install -e ".[dev]"
```

For training dependencies:

```bash
pip install -e ".[training]"
```

## Using the Model

```python
from translator import Transformer

model = Transformer(
    d_model=512,
    ffn_hidden=2048,
    num_heads=8,
    drop_prob=0.1,
    num_layers=6,
    max_sequence_length=200,
    english_vocab_size=127,
    punjabi_vocab_size=132,
)
```

Load the published state dictionary:

```python
import torch

# Download the published checkpoint from:
# https://doi.org/10.34740/kaggle/m/797621

state = torch.load(
    "/path/to/translator_engtopuj_epoch_2.pth",
    map_location="cpu",
    weights_only=True,
)

model.load_state_dict(state, strict=True)
model.eval()
```

Exact text inference additionally requires the provided English/Punjabi vocabularies, attention masks, and autoregressive decoding procedure.

See the published Kaggle notebook for the complete inference workflow.

## Published Notebook

**Transformer from Scratch: English → Punjabi**

The public Kaggle notebook:

- reconstructs the exact 6-layer architecture
- audits the checkpoint
- verifies the parameter count
- strict-loads the state dictionary
- performs character-level autoregressive inference
- documents real qualitative outputs and limitations
- requires no retraining

Model DOI:

https://doi.org/10.34740/kaggle/m/797621

## Limitations

- The flagship artifact is an early two-epoch checkpoint.
- No held-out automatic translation metric was recorded.
- Character-level decoding is computationally inefficient.
- Semantic fidelity is inconsistent.
- The mixed training corpus introduces domain bias.
- Inference currently uses greedy decoding.
- The project is an educational/research prototype.

## Future Work

Potential improvements include:

- explicit train/validation/test splits
- BLEU and chrF evaluation
- human translation assessment
- SentencePiece/BPE tokenization
- longer monitored training
- beam-search decoding
- comparison with pretrained multilingual translation systems

## References

- Vaswani et al., _Attention Is All You Need_
- OPUS-100
- Samanantar: _The Largest Publicly Available Parallel Corpora Collection for 11 Indic Languages_

## License

Code in this repository is released under the **MIT License**.

External datasets and third-party resources remain subject to their respective licenses and terms.
