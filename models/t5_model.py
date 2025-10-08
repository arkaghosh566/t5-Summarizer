import torch
import torch.nn as nn
from .attention import MultiHeadAttention, FeedForward
from .positional_encoding import positional_encoding

class T5Block(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, is_decoder=False):
        super().__init__()
        self.is_decoder = is_decoder

        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.ln1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        if is_decoder:
            self.cross_attn = MultiHeadAttention(d_model, num_heads)
            self.ln2 = nn.LayerNorm(d_model)
            self.dropout2 = nn.Dropout(dropout)

        self.ff = FeedForward(d_model, d_ff, dropout)
        self.ln3 = nn.LayerNorm(d_model)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x, mask=None, kv=None, kv_mask=None):
        # Self-attention
        _x = x
        x = self.ln1(x)
        x = self.self_attn(x, mask=mask)
        x = _x + self.dropout1(x)

        if self.is_decoder and kv is not None:
            # Cross-attention
            _x = x
            x = self.ln2(x)
            x = self.cross_attn(x, kv=kv, mask=kv_mask)
            x = _x + self.dropout2(x)

        # Feedforward
        _x = x
        x = self.ln3(x)
        x = self.ff(x)
        x = _x + self.dropout3(x)

        return x

class T5Encoder(nn.Module):
    def __init__(self, embedding, seq_len, d_model, num_heads, num_layers, d_ff, dropout):
        super().__init__()
        self.embed = embedding
        self.pos = positional_encoding(seq_len, d_model)
        self.blocks = nn.ModuleList([T5Block(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])

    def forward(self, x, mask=None):
        x = self.embed(x)
        pos = positional_encoding(x.size(1), x.size(2)).to(x.device)
        x = x + pos
        for block in self.blocks:
            x = block(x, mask)
        return x

class T5Decoder(nn.Module):
    def __init__(self, embedding, seq_len, d_model, num_heads, num_layers, d_ff, dropout=0.1):
        super().__init__()
        self.embed = embedding
        self.pos = positional_encoding(seq_len, d_model)
        self.blocks = nn.ModuleList([
            T5Block(d_model, num_heads, d_ff, dropout, is_decoder=True)
            for _ in range(num_layers)
        ])
        self.final_ln = nn.LayerNorm(d_model)
        self.linear = nn.Linear(d_model, embedding.num_embeddings)

    def forward(self, x, enc_out, src_mask=None, tgt_mask=None):
        x = self.embed(x)
        pos = positional_encoding(x.size(1), x.size(2)).to(x.device)
        x = x + pos
        for block in self.blocks:
            x = block(x, mask=tgt_mask, kv=enc_out, kv_mask=src_mask)
        return self.linear(self.final_ln(x))

class T5(nn.Module):
    def __init__(self, config):
        super().__init__()
        shared_embedding = nn.Embedding(config["vocab_size"], config["d_model"])
        self.encoder = T5Encoder(
            shared_embedding, config["seq_len"], config["d_model"],
            config["num_heads"], config["num_layers"],
            config["d_ff"], config["dropout"]
        )
        self.decoder = T5Decoder(
            shared_embedding, config["seq_len"], config["d_model"],
            config["num_heads"], config["num_layers"],
            config["d_ff"], config["dropout"]
        )

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        enc = self.encoder(src, src_mask)
        return self.decoder(tgt, enc, src_mask, tgt_mask)