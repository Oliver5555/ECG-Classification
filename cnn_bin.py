import ast
import numpy as np
import pandas as pd
import wfdb
import optuna
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
from pathlib import Path
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

DATA_ROOT       = Path("Data/PTB-XL-ECG")
SAMPLING_RATE   = 100
TEST_FOLD       = 10
VAL_FOLD        = 9
BATCH_SIZE      = 32
NUM_EPOCHS      = 100
PATIENCE        = 20
MIN_DELTA       = 0.005
LR              = 0.001
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data loading
def load_raw_data(df, sr, path):
    filenames = df.filename_lr if sr == 100 else df.filename_hr
    data = [wfdb.rdsamp(str(path / f))[0] for f in filenames]
    return np.stack(data)

Y = pd.read_csv(DATA_ROOT / "ptbxl_database.csv", index_col="ecg_id")
Y.scp_codes = Y.scp_codes.apply(ast.literal_eval)
scp_df = pd.read_csv(DATA_ROOT / "scp_statements.csv", index_col=0)
scp_to_super = scp_df.diagnostic_class.dropna().to_dict()
Y["super"] = Y.scp_codes.apply(lambda codes: list({scp_to_super[c] for c in codes if c in scp_to_super}))

#  binary labels: 1 if "NORM" is in superclasses, 0 otherwise
Y["binary_label"] = Y["super"].apply(lambda x: 1 if "NORM" in x else 0)

train_idx = (Y.strat_fold != TEST_FOLD) & (Y.strat_fold != VAL_FOLD)
val_idx   = (Y.strat_fold == VAL_FOLD)
test_idx  = (Y.strat_fold == TEST_FOLD)

X_all = load_raw_data(Y, SAMPLING_RATE, DATA_ROOT)
X_train, X_val, X_test = X_all[train_idx.values], X_all[val_idx.values], X_all[test_idx.values]

# Binary labels instead of multi-label
y_train = Y.loc[train_idx, "binary_label"].values
y_val = Y.loc[val_idx, "binary_label"].values
y_test = Y.loc[test_idx, "binary_label"].values

print(f"Training set - Normal: {y_train.sum()}, Abnormal: {len(y_train) - y_train.sum()}")
print(f"Validation set - Normal: {y_val.sum()}, Abnormal: {len(y_val) - y_val.sum()}")
print(f"Test set - Normal: {y_test.sum()}, Abnormal: {len(y_test) - y_test.sum()}")

# Data augmentation
class ECGAugment:
    def __init__(self, noise_std=0.02, shift_max=100):
        self.noise_std = noise_std
        self.shift_max = shift_max

    def __call__(self, x):
        shift = np.random.randint(-self.shift_max, self.shift_max)
        x = np.roll(x, shift, axis=1)
        x += np.random.normal(0, self.noise_std, x.shape)
        return x

class ECGDataset(data.Dataset):
    def __init__(self, X, y, augment=None):
        self.X = X
        self.y = y
        self.aug = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].T
        if self.aug:
            x = self.aug(x)
        x = x.astype(np.float32)
        y = self.y[idx].astype(np.float32) 
        return torch.from_numpy(x), torch.tensor(y)

train_loader = data.DataLoader(ECGDataset(X_train, y_train, ECGAugment()), batch_size=BATCH_SIZE, shuffle=True)
val_loader   = data.DataLoader(ECGDataset(X_val, y_val), batch_size=BATCH_SIZE)
test_loader  = data.DataLoader(ECGDataset(X_test, y_test), batch_size=BATCH_SIZE)

# Model architecture
class ECG_CNN(nn.Module):
    def __init__(self, in_ch=12, n_classes=1):  # Changed to 1 output for binary classification
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv1d(in_ch, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU())
        self.conv3 = nn.Sequential(nn.Conv1d(64, 128, kernel_size=5, padding=2), nn.BatchNorm1d(128), nn.ReLU())
        self.pool = nn.MaxPool1d(2)

        with torch.no_grad():
            dummy = torch.zeros(1, in_ch, SAMPLING_RATE * 10)
            dummy = self.pool(self.conv3(self.pool(self.conv2(self.pool(self.conv1(dummy))))))
            flat_size = dummy.view(1, -1).shape[1]

        self.fc1 = nn.Linear(flat_size, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, n_classes)

    def forward(self, x):
        x = self.pool(self.conv1(x))
        x = self.pool(self.conv2(x))
        x = self.pool(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = self.dropout(torch.relu(self.fc1(x)))
        return self.fc2(x)

model = ECG_CNN(in_ch=12, n_classes=1).to(DEVICE) 

# Loss function
pos_weight = torch.tensor([len(y_train) / y_train.sum() - 1], device=DEVICE)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer  = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
scheduler  = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=3e-3, epochs=NUM_EPOCHS, steps_per_epoch=len(train_loader), pct_start=0.3)

# Train and validation
def train_one_epoch(model, loader, criterion, optimizer, scheduler, device):
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb).squeeze(1)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_trues, all_probs = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb).squeeze(1)
            loss = criterion(logits, yb)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs > 0.5).astype(int)
            all_preds.extend(preds)
            all_trues.extend(yb.cpu().numpy())
            all_probs.extend(probs)
            total_loss += loss.item()
    
    y_pred = np.array(all_preds)
    y_true = np.array(all_trues)
    y_prob = np.array(all_probs)
    
    f1 = f1_score(y_true, y_pred)
    return total_loss / len(loader), f1, y_true, y_pred, y_prob

# Training loop
train_losses, val_losses = [], []
best_val_f1 = 0.0
no_improve = 0

for epoch in range(1, NUM_EPOCHS + 1):
    train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, DEVICE)
    val_loss, val_f1, _, _, _ = validate(model, val_loader, criterion, DEVICE)
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print(f"Epoch {epoch}/{NUM_EPOCHS} — Train loss: {train_loss:.4f}, Val loss: {val_loss:.4f}, Val F1: {val_f1:.4f}")

    if val_f1 > best_val_f1 + MIN_DELTA:
        best_val_f1 = val_f1
        torch.save(model.state_dict(), "best_model.pt")
        no_improve = 0
    else:
        no_improve += 1
        if no_improve >= PATIENCE:
            print(f"Early stopping after {epoch} epochs (best_val_f1={best_val_f1:.4f}).")
            break

# Thresholds
model.load_state_dict(torch.load("best_model.pt", weights_only=True))
_, _, _, val_true, _, val_probs = validate(model, val_loader, criterion, DEVICE)

def objective(trial):
    threshold = trial.suggest_float("threshold", 0.1, 0.9)
    preds = (val_probs > threshold).astype(int)
    return f1_score(val_true, preds)

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50)

best_threshold = study.best_params["threshold"]
print(f"\nOptimal threshold: {best_threshold:.3f}")

# Test
model.load_state_dict(torch.load("best_model.pt"))
test_loss, test_f1, test_true, test_pred_default, test_probs = validate(model, test_loader, criterion, DEVICE)



print(f"Test Loss: {test_loss:.4f}")
print(f"Accuracy: {accuracy_score(test_true, test_pred_default):.4f}")
print(f"Precision: {precision_score(test_true, test_pred_default):.4f}")
print(f"Recall: {recall_score(test_true, test_pred_default):.4f}")
print(f"F1-score: {f1_score(test_true, test_pred_default):.4f}")

print("\nConfusion Matrix:")
tn, fp, fn, tp = confusion_matrix(test_true, test_pred_default).ravel()
print(f"True Negatives:  {tn}")
print(f"False Positives: {fp}")
print(f"False Negatives: {fn}")
print(f"True Positives:  {tp}")
