import torch
from torch.utils.data import Dataset
import torch.nn as nn

class SummarizationDataset(Dataset):
    def __init__(self, data, tokenizer, seq_len):
        self.data = data
        self.tokenizer = tokenizer
        self.seq_len = seq_len

    def __len__(self): 
        return len(self.data)

    def __getitem__(self, idx):
        x = self.tokenizer.encode("summarize: " + self.data[idx]["text"], self.seq_len)
        y = self.tokenizer.encode(self.data[idx]["summary"], self.seq_len)
        return torch.tensor(x), torch.tensor(y)

def collate_fn(batch, pad_token_id):
    return (
        nn.utils.rnn.pad_sequence([b[0] for b in batch], batch_first=True, padding_value=pad_token_id),
        nn.utils.rnn.pad_sequence([b[1] for b in batch], batch_first=True, padding_value=pad_token_id)
    )