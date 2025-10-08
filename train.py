import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
import os

from config import *
from models.t5_model import T5
from data.dataset import SummarizationDataset, collate_fn
from data.tokenizer import CustomTokenizer, train_tokenizer

def load_data():
    df_train = pd.read_csv(f"{DATA_PATH}/train.csv").dropna()
    df_val = pd.read_csv(f"{DATA_PATH}/validation.csv").dropna()

    # Reduce size for quick training
    df_train = df_train.sample(28000)
    df_val = df_val.sample(3000)

    train_data = [{"text": a, "summary": s} for a, s in zip(df_train['article'], df_train['highlights'])]
    val_data = [{"text": a, "summary": s} for a, s in zip(df_val['article'], df_val['highlights'])]

    # Save plain text for tokenizer training
    os.makedirs("tokenizer", exist_ok=True)
    with open("tokenizer/train_text.txt", "w") as f:
        for x in df_train['article']:
            f.write(x + "\n")
    
    return train_data, val_data

def main():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load and prepare data
    train_data, val_data = load_data()
    
    # Train tokenizer
    train_tokenizer("tokenizer/train_text.txt", VOCAB_SIZE)
    tokenizer = CustomTokenizer()
    
    # Create datasets and dataloaders
    train_ds = SummarizationDataset(train_data, tokenizer, SEQ_LEN)
    train_loader = DataLoader(
        train_ds, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        collate_fn=lambda batch: collate_fn(batch, tokenizer.pad_token_id)
    )
    
    # Initialize model
    model = T5({
        "vocab_size": VOCAB_SIZE, "seq_len": SEQ_LEN, "d_model": D_MODEL, 
        "num_heads": NUM_HEADS, "num_layers": NUM_LAYERS, "d_ff": D_FF, "dropout": DROPOUT
    }).to(DEVICE)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    
    # Training loop
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        total_tokens = 0
        correct_tokens = 0

        for src, tgt in train_loader:
            src, tgt = src.to(DEVICE), tgt.to(DEVICE)
            tgt_inp = tgt[:, :-1]
            tgt_out = tgt[:, 1:]

            src_mask = (src != tokenizer.pad_token_id).unsqueeze(1).unsqueeze(2)
            tgt_mask = torch.tril(torch.ones((tgt_inp.size(1), tgt_inp.size(1)), device=DEVICE)).unsqueeze(0).unsqueeze(1)

            out = model(src, tgt_inp, src_mask, tgt_mask)

            # Loss
            loss = loss_fn(out.view(-1, VOCAB_SIZE), tgt_out.contiguous().view(-1))
            total_loss += loss.item()

            # Accuracy
            predictions = out.argmax(dim=-1)
            mask = tgt_out != tokenizer.pad_token_id
            correct = (predictions == tgt_out) & mask
            correct_tokens += correct.sum().item()
            total_tokens += mask.sum().item()

            # Backprop
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        accuracy = 100 * correct_tokens / total_tokens
        print(f"Epoch {epoch+1}: Loss = {total_loss:.4f}, Accuracy = {accuracy:.2f}%")

if __name__ == "__main__":
    main()