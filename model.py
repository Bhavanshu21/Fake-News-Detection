import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizer, RobertaModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import pandas as pd
import numpy as np
import re

# -----------------------------
# 1. Load PHEME dataset
# -----------------------------
DATA_DIR = "pheme"  # path to your PHEME dataset root

events = ["CharlieHebdo", "Ferguson", "GermanwingsCrash", "OttawaShooting", "SydneySiege"]
data = []

def clean_text(text):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\S+", "", text)
    text = re.sub(r"#\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

for event in events:
    event_dir = os.path.join(DATA_DIR, event)
    for label_type, label in [("rumours", 1), ("non-rumours", 0)]:
        label_dir = os.path.join(event_dir, label_type)
        if not os.path.exists(label_dir):
            continue
        for tweet_id in os.listdir(label_dir):
            # --- Source tweet ---
            source_dir = os.path.join(label_dir, tweet_id, "source-tweet")
            source_file = os.path.join(source_dir, f"{tweet_id}.json")
            if os.path.exists(source_file):
                with open(source_file, "r", encoding="utf-8") as f:
                    tweet_json = json.load(f)
                text = clean_text(tweet_json.get("text", ""))
                data.append({"text": text, "label": label})

            # --- Reactions ---
            reactions_dir = os.path.join(label_dir, tweet_id, "reactions")
            if os.path.exists(reactions_dir):
                for reaction_file in os.listdir(reactions_dir):
                    if reaction_file.endswith(".json"):
                        with open(os.path.join(reactions_dir, reaction_file), "r", encoding="utf-8") as f:
                            reaction_json = json.load(f)
                        text = clean_text(reaction_json.get("text", ""))
                        data.append({"text": text, "label": label})  # same label as source

df = pd.DataFrame(data)
print(f"Total tweets (source + reactions): {len(df)}")
print(df['label'].value_counts())

# -----------------------------
# 2. Train-test split
# -----------------------------
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['text'].values, df['label'].values, test_size=0.2, random_state=42, stratify=df['label']
)

# -----------------------------
# 3. Tokenization
# -----------------------------
tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
MAX_LEN = 128

def tokenize(texts):
    return tokenizer(
        list(texts),
        padding='max_length',
        truncation=True,
        max_length=MAX_LEN,
        return_tensors='pt'
    )

train_encodings = tokenize(train_texts)
test_encodings = tokenize(test_texts)

# -----------------------------
# 4. Dataset class
# -----------------------------
class PhemeDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

train_dataset = PhemeDataset(train_encodings, train_labels)
test_dataset = PhemeDataset(test_encodings, test_labels)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# -----------------------------
# 5. Hybrid Model: RoBERTa -> CNN -> BiLSTM
# -----------------------------
class HybridModel(nn.Module):
    def __init__(self):
        super(HybridModel, self).__init__()
        self.roberta = RobertaModel.from_pretrained('roberta-base')
        self.roberta.requires_grad_(False)  # Freeze RoBERTa
        
        self.conv1 = nn.Conv1d(in_channels=768, out_channels=128, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(input_size=128, hidden_size=64, num_layers=1, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(64*2, 2)
        
    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
            x = outputs.last_hidden_state  # [batch, seq_len, 768]
        
        x = x.permute(0, 2, 1)           # [batch, 768, seq_len] for Conv1d
        x = self.relu(self.conv1(x))
        x = x.permute(0, 2, 1)           # [batch, seq_len, 128] for LSTM
        x, _ = self.lstm(x)
        x = self.dropout(x[:, -1, :])    # take last token
        x = self.fc(x)
        return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
model = HybridModel().to(device)

# -----------------------------
# 6. Weighted loss for class imbalance
# -----------------------------
class_counts = np.bincount(train_labels)
class_weights = torch.tensor([sum(class_counts)/c for c in class_counts], dtype=torch.float).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
EPOCHS = 10

# -----------------------------
# 7. Training loop with checkpoints
# -----------------------------
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for step, batch in enumerate(train_loader, 1):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        optimizer.zero_grad()
        outputs = model(input_ids, attention_mask)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        if step % 100 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} - Step {step}/{len(train_loader)} - Loss: {total_loss/step:.4f}")
    
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1} finished - Avg Loss: {avg_loss:.4f}")
    
    # Save checkpoint after each epoch
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"hybrid_epoch{epoch+1}.pt")
    torch.save({
        'epoch': epoch+1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': avg_loss
    }, checkpoint_path)
    print(f"Checkpoint saved: {checkpoint_path}")

# -----------------------------
# 8. Save final trained model
# -----------------------------
FINAL_MODEL_PATH = "hybrid_final_model.pt"
torch.save(model.state_dict(), FINAL_MODEL_PATH)
print(f"Final trained model saved at: {FINAL_MODEL_PATH}")

# -----------------------------
# 9. Evaluation
# -----------------------------
model.eval()
preds, true_labels = [], []

with torch.no_grad():
    for batch in test_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        outputs = model(input_ids, attention_mask)
        predictions = torch.argmax(outputs, dim=1)
        preds.extend(predictions.cpu().numpy())
        true_labels.extend(labels.cpu().numpy())

acc = accuracy_score(true_labels, preds)
precision, recall, f1, _ = precision_recall_fscore_support(true_labels, preds, average='binary')

print(f"Accuracy: {acc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")

# -----------------------------
# 10. Inference function
# -----------------------------
def predict_tweets(model, tokenizer, texts, max_len=128, device=device):
    """
    texts: single string or list of strings
    returns: list of predictions (0 = non-rumour, 1 = rumour)
    """
    if isinstance(texts, str):
        texts = [texts]
    
    encodings = tokenizer(
        texts,
        padding='max_length',
        truncation=True,
        max_length=max_len,
        return_tensors='pt'
    )
    
    model.eval()
    input_ids = encodings['input_ids'].to(device)
    attention_mask = encodings['attention_mask'].to(device)
    
    with torch.no_grad():
        outputs = model(input_ids, attention_mask)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
    
    return preds.tolist()

# -----------------------------
# Example usage
# -----------------------------
sample_tweets = [
    "Breaking: Explosion reported in downtown area, police on scene.",
    "I just had coffee, and it was amazing!"
]

predictions = predict_tweets(model, tokenizer, sample_tweets)
for tweet, pred in zip(sample_tweets, predictions):
    label = "Rumour" if pred == 1 else "Non-Rumour"
    print(f"Tweet: {tweet}\nPrediction: {label}\n")
