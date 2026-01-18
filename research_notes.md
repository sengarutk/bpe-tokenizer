# Research Notes — Tokenization (BPE)

## Motivation

Tokenization is a critical but often overlooked component of large language models.
It directly affects:
- Sequence length
- Memory usage
- Attention cost
- Inference latency

Understanding tokenization is essential for efficiency research.

---

## Method

I trained a Byte Pair Encoding (BPE) tokenizer from scratch using:
- WikiText-2 raw text
- Vocabulary size: 8,000
- Whitespace pre-tokenization

Special tokens were added explicitly to support sequence models.

---

## Observations

- Frequent subwords emerge naturally (e.g., "tion", "ing")
- Rare words are decomposed into meaningful units
- Token length varies significantly based on word morphology

Shorter token sequences reduce attention cost but may increase vocabulary size.

---

## Key Insight

Tokenization introduces a trade-off between:
- Vocabulary size
- Sequence length
- Computational efficiency

This trade-off is central to LLM inference optimization.

---

## Relevance to Future Work

This tokenizer will be used in:
- MiniGPT implementation
- KV-cache efficiency analysis
- Quantization experiments

Tokenization choices directly affect downstream performance.
