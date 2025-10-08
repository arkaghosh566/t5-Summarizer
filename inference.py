import torch
from models.t5_model import T5
from data.tokenizer import CustomTokenizer
from config import *

def summarize(text, model, tokenizer, device, seq_len=SEQ_LEN):
    model.eval()
    input_ids = tokenizer.encode("summarize: " + text, seq_len)
    input_tensor = torch.tensor([input_ids]).to(device)
    src_mask = (input_tensor != tokenizer.pad_token_id).unsqueeze(1).unsqueeze(2)
    decoder_input = torch.tensor([[tokenizer.sos_token_id]]).to(device)

    for _ in range(seq_len):
        tgt_mask = torch.tril(torch.ones((decoder_input.size(1), decoder_input.size(1)), device=device)).unsqueeze(0).unsqueeze(1)
        logits = model(input_tensor, decoder_input, src_mask=src_mask, tgt_mask=tgt_mask)
        next_token = logits[:, -1].argmax(-1, keepdim=True)
        decoder_input = torch.cat([decoder_input, next_token], dim=1)
        if next_token.item() == tokenizer.eos_token_id:
            break

    return tokenizer.decode(decoder_input[0].tolist()[1:])

def main():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load tokenizer
    tokenizer = CustomTokenizer(TOKENIZER_PATH)
    
    # Load model
    model = T5({
        "vocab_size": VOCAB_SIZE, "seq_len": SEQ_LEN, "d_model": D_MODEL, 
        "num_heads": NUM_HEADS, "num_layers": NUM_LAYERS, "d_ff": D_FF, "dropout": DROPOUT
    }).to(DEVICE)
    
    # Load trained weights (you'll need to add model saving/loading functionality)
    # model.load_state_dict(torch.load("model_weights.pth"))
    
    # Example usage
    text = """Docker is a set of platform as a service (PaaS) products that use OS-level virtualization to deliver software in packages called containers.[5] The service has both free and premium tiers. 
    The software that hosts the containers is called Docker Engine.[6] It was first released in 2013 and is developed by Docker, Inc.[7]"""
    
    summary = summarize(text, model, tokenizer, DEVICE)
    print("Summary:", summary)

if __name__ == "__main__":
    main()