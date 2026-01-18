from tokenizers import Tokenizer
import matplotlib.pyplot as plt
import numpy as np

tokenizer = Tokenizer.from_file("bpe_tokenizer.json")

sample_texts = [
    "Transformers are powerful models for sequence modeling.",
    "Tokenization strongly affects efficiency and performance.",
    "Byte Pair Encoding learns frequent subword patterns."
]

token_lengths = []

for text in sample_texts:
    encoding = tokenizer.encode(text)
    token_lengths.append(len(encoding.tokens))
    print(f"Text: {text}")
    print(f"Tokens: {encoding.tokens}")
    print("-" * 50)

# Plot token lengths
plt.bar(range(len(token_lengths)), token_lengths)
plt.xlabel("Sentence index")
plt.ylabel("Number of tokens")
plt.title("Token Length per Sentence")
plt.show()
