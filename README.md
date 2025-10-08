# T5 Summarizer

A PyTorch implementation of T5 model for text summarization, trained on CNN/DailyMail dataset.

## Project Structure


## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
Prepare data:

Download CNN/DailyMail dataset

Update DATA_PATH in config.py
```

## Training
```bash
python train.py
```
## Inference
```bash
python inference.py
```

## Model Architecture
Encoder-Decoder Transformer architecture
Multi-head attention

Positional encoding

Layer normalization and residual connections


## Configuration
Modify config.py to adjust model size, training parameters, and paths..



### 11. models/__init__.py
```python
from .t5_model import T5, T5Encoder, T5Decoder, T5Block
from .attention import MultiHeadAttention, FeedForward
from .positional_encoding import positional_encoding

__all__ = [
    'T5', 'T5Encoder', 'T5Decoder', 'T5Block',
    'MultiHeadAttention', 'FeedForward', 'positional_encoding'
]
```

### 12. data/init.py

```python

from .dataset import SummarizationDataset, collate_fn
from .tokenizer import CustomTokenizer, train_tokenizer

__all__ = [
    'SummarizationDataset', 'collate_fn',
    'CustomTokenizer', 'train_tokenizer'
]
```


### 13. utils/init.py
```python
# Utility functions can be added here
```