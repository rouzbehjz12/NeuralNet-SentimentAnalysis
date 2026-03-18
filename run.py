import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from run_helpers import load_vocab_and_embeddings, EncoderClassifier, load_test_data
from pathlib import Path
import csv

# model hyperparameters and other configurations
BATCH_SIZE = 1024
n_head = 4 # embedding dim (d) has to be divisible by n_head
mlp_hidden_d = 500
n_transformer_blocks = 6
max_seq_len = 128
add_class_token = False

# get paths to needed files
BASE_DIR = Path(__file__).resolve().parent

MODEL_FILE = BASE_DIR / "trainedEncoderClassifier.pt"
VOCAB_FILE = BASE_DIR / "vocab_embeddings" / "vocab.pkl"
EMB_FILE = BASE_DIR / "vocab_embeddings" / "embeddings100.npy"
TEST_FILE = BASE_DIR / "twitter-datasets" / "test_data.txt"
SUBMISSION_FILE = BASE_DIR / "submission.csv"


# load vocab and embeddings
vocab, embeddings = load_vocab_and_embeddings(VOCAB_FILE, EMB_FILE)
d = embeddings.shape[1]

# set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using devide: ", device)

# load trained model from file
save = torch.load(MODEL_FILE, map_location=device)
model = EncoderClassifier(d, n_head, mlp_hidden_d, max_seq_len, n_transformer_blocks, add_class_token, device).to(device)
model.load_state_dict(save["model"])
model.eval()

# load test set
ids, X_test, lengths = load_test_data(vocab, embeddings, TEST_FILE, device)
print("Test data shape:", X_test.shape)

test_ds = TensorDataset(X_test, lengths)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

# predict on test data
all_preds = []
with torch.no_grad():
    for (xb, lengths_b) in test_loader:
        preds = model(xb, lengths_b, device).squeeze().round()
        all_preds.append(preds.cpu().numpy())

all_preds = np.concatenate(all_preds, axis=0)
print("Got predictions for", len(all_preds), "tweets")

# Map {0,1} -> {-1,1}
all_preds_mapped = np.where(all_preds == 1, 1, -1)

# write predictions to submission file
with open(SUBMISSION_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Id", "Prediction"])
    for id_val, pred in zip(ids, all_preds_mapped):
        writer.writerow([int(id_val), int(pred)])

print(f"Saved submission file to {SUBMISSION_FILE}")