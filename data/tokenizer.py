import os
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers, processors

class CustomTokenizer:
    def __init__(self, path="tokenizer/tokenizer.json"):
        self.tokenizer = Tokenizer.from_file(path)
        self.pad_token_id = self.tokenizer.token_to_id("<pad>")
        self.eos_token_id = self.tokenizer.token_to_id("</s>")
        self.sos_token_id = self.tokenizer.token_to_id("<s>")

    def encode(self, text, max_len=256):
        ids = self.tokenizer.encode(text).ids[:max_len]
        return ids + [self.eos_token_id]

    def decode(self, ids):
        return self.tokenizer.decode(ids)

def train_tokenizer(text_file, vocab_size=8000, save_path="tokenizer/tokenizer.json"):
    os.makedirs("tokenizer", exist_ok=True)
    
    tokenizer = Tokenizer(models.BPE())
    tokenizer.normalizer = normalizers.Sequence([normalizers.NFD(), normalizers.Lowercase(), normalizers.StripAccents()])
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<pad>", "<s>", "</s>"])
    tokenizer.train([text_file], trainer=trainer)
    tokenizer.save(save_path)