# Model and training configuration
VOCAB_SIZE = 8000
SEQ_LEN = 256
D_MODEL = 128
NUM_HEADS = 4
NUM_LAYERS = 2
D_FF = 512
DROPOUT = 0.1
BATCH_SIZE = 8
EPOCHS = 300
LEARNING_RATE = 5e-4

# Paths
TOKENIZER_PATH = "tokenizer/tokenizer.json"
DATA_PATH = "/kaggle/input/newspaper-text-summarization-cnn-dailymail/cnn_dailymail"