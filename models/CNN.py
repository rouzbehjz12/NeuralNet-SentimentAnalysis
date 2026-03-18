# File paths are specified relative to the root project folder project-2-lro2
# When executing script from different directory, please adjust paths accordingly


import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split, ConcatDataset
import numpy as np
import pickle

# Check for M1/M2 GPU (MPS)
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
print(f"Using device: {device}")

# --- LAZY LOADER ---
class LazyTextDataset(Dataset):
    def __init__(self, filename, vocab, pad_idx, max_len=50, label=None):
        self.vocab = vocab
        self.pad_idx = pad_idx
        self.max_len = max_len
        self.label = label
        
        # Load strings only
        print(f"Loading raw text from {filename}...")
        with open(filename, 'r', encoding='utf-8') as f:
            self.lines = [line.strip() for line in f]
            
    def __len__(self):
        return len(self.lines)
    
    def __getitem__(self, idx):
        # Convert to numbers on-the-fly
        line = self.lines[idx]
        words = line.split()
        idxs = [self.vocab.get(w, -1) for w in words]
        idxs = [i for i in idxs if i != -1]
        
        if len(idxs) < self.max_len:
            idxs += [self.pad_idx] * (self.max_len - len(idxs))
        else:
            idxs = idxs[:self.max_len]
            
        return torch.tensor(idxs, dtype=torch.long), torch.tensor([self.label], dtype=torch.float32)

def load_data():
    print("Loading vocab and embeddings...")
    with open("vocab_embeddings/vocab.pkl", "rb") as f:
        vocab = pickle.load(f)
    embeddings = np.load("vocab_embeddings/embeddings100.npy")
    pad_idx = len(vocab)
    embeddings = np.vstack([embeddings, np.zeros((1, embeddings.shape[1]))])
    return vocab, torch.tensor(embeddings, dtype=torch.float32), pad_idx

class TextCNN(nn.Module):
    def __init__(self, embedding_matrix, hidden_dim=100):
        super(TextCNN, self).__init__()
        self.embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=False)
        self.conv = nn.Conv1d(in_channels=embedding_matrix.shape[1], out_channels=hidden_dim, kernel_size=3)
        self.fc = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        embeds = self.embedding(x).permute(0, 2, 1)
        feature_map = torch.relu(self.conv(embeds))
        pooled = torch.max(feature_map, dim=2)[0]
        return torch.sigmoid(self.fc(self.dropout(pooled)))

def main():
    EPOCHS = 10
    BATCH_SIZE = 64
    
    vocab, embedding_tensor, pad_idx = load_data()
    
    # Pointing to FULL dataset
    pos_ds = LazyTextDataset("twitter-datasets/train_pos_full.txt", vocab, pad_idx, label=1.0)
    neg_ds = LazyTextDataset("twitter-datasets/train_neg_full.txt", vocab, pad_idx, label=0.0)
    full_dataset = ConcatDataset([pos_ds, neg_ds])
    
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    print(f"Training on {train_size} samples, Validating on {val_size} samples")
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, num_workers=2)
    
    model = TextCNN(embedding_tensor).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()
    
    print("--- Starting Full Training ---")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for i, (X, y) in enumerate(train_loader):
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            if i % 1000 == 0:
                print(f"Epoch {epoch+1} | Batch {i}/{len(train_loader)} | Loss: {loss.item():.4f}")
                
        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                preds = (model(X) > 0.5).float()
                correct += (preds == y).sum().item()
                total += y.size(0)
        
        print(f"Epoch {epoch+1} DONE | Val Acc: {100*correct/total:.2f}%")

if __name__ == "__main__":
    main()