from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from datasets import load_dataset

# -------------------------
# Load dataset (lightweight)
# -------------------------
dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")

texts = [item["text"] for item in dataset if len(item["text"]) > 0]

# -------------------------
# Initialize tokenizer
# -------------------------
tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = Whitespace()

trainer = BpeTrainer(
    vocab_size=8000,
    special_tokens=["[UNK]", "[PAD]", "[BOS]", "[EOS]"]
)

# -------------------------
# Train
# -------------------------
tokenizer.train_from_iterator(texts, trainer=trainer)

# -------------------------
# Save
# -------------------------
tokenizer.save("bpe_tokenizer.json")

print("Tokenizer trained and saved.")
print("Vocab size:", tokenizer.get_vocab_size())
