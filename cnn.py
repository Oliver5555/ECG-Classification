import ast
import numpy as np
import pandas as pd
import wfdb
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
    confusion_matrix
)
import torch.nn.functional as F
import optuna
import matplotlib.pyplot as plt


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

# Split folds
train_idx = (Y.strat_fold != TEST_FOLD) & (Y.strat_fold != VAL_FOLD)
val_idx   = (Y.strat_fold == VAL_FOLD)
test_idx  = (Y.strat_fold == TEST_FOLD)

X_all = load_raw_data(Y, SAMPLING_RATE, DATA_ROOT)
X_train, X_val, X_test = X_all[train_idx.values], X_all[val_idx.values], X_all[test_idx.values]

# Setup multi label
mlb = MultiLabelBinarizer()
y_all = mlb.fit_transform(Y["super"])
y_train, y_val, y_test = y_all[train_idx.values], y_all[val_idx.values], y_all[test_idx.values]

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
        return torch.from_numpy(x), torch.from_numpy(y)

train_loader = data.DataLoader(ECGDataset(X_train, y_train, ECGAugment()), batch_size=BATCH_SIZE, shuffle=True)
val_loader   = data.DataLoader(ECGDataset(X_val, y_val), batch_size=BATCH_SIZE)
test_loader  = data.DataLoader(ECGDataset(X_test, y_test), batch_size=BATCH_SIZE)

# Model architecture
class ECG_CNN(nn.Module):
    def __init__(self, in_ch=12, n_classes=5):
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

model = ECG_CNN(in_ch=12, n_classes=y_train.shape[1]).to(DEVICE)

# Loss function
class_weight = torch.tensor([1.0 / (y_train[:, i].mean() + 1e-6) for i in range(y_train.shape[1])], device=DEVICE)

class WeightedFocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, class_weight=None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.class_weight = class_weight

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", weight=self.class_weight)
        pt = torch.exp(-bce)
        loss = self.alpha * (1 - pt) ** self.gamma * bce
        return loss.mean()

criterion = WeightedFocalLoss(alpha=1, gamma=2, class_weight=class_weight)

optimizer  = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
scheduler  = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=3e-3, epochs=NUM_EPOCHS, steps_per_epoch=len(train_loader), pct_start=0.3)

# Train and validation
def train_one_epoch(model, loader, criterion, optimizer, scheduler, device):
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_trues = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs > 0.5).astype(int)
            all_preds.append(preds)
            all_trues.append(yb.cpu().numpy())
            total_loss += loss.item()
    y_pred = np.vstack(all_preds)
    y_true = np.vstack(all_trues)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return total_loss / len(loader), macro_f1, y_true, y_pred

# Training loop
train_losses, val_losses = [], []
best_val_f1 = 0.0
no_improve = 0

for epoch in range(1, NUM_EPOCHS + 1):
    train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, DEVICE)
    val_loss, val_f1, _, _ = validate(model, val_loader, criterion, DEVICE)
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print(f"Epoch {epoch}/{NUM_EPOCHS} — Train loss: {train_loss:.4f}, Val loss: {val_loss:.4f}, Val macro-F1: {val_f1:.4f}")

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
model.eval()
val_probs_list, val_true_list = [], []
with torch.no_grad():
    for xb, yb in val_loader:
        xb = xb.to(DEVICE)
        logits = model(xb)
        probs = torch.sigmoid(logits).cpu().numpy()
        val_probs_list.append(probs)
        val_true_list.append(yb.numpy())
val_probs = np.vstack(val_probs_list)
val_true  = np.vstack(val_true_list)
num_classes = val_probs.shape[1]

def objective(trial):
    thresholds = np.array([trial.suggest_float(f"t{i}", 0.1, 0.9) for i in range(num_classes)])
    preds = (val_probs > thresholds).astype(int)
    return f1_score(val_true, preds, average='macro')

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50)

best_thresh = np.array([study.best_params[f"t{i}"] for i in range(num_classes)])
print("Optimized thresholds:")
for cls, thr in zip(mlb.classes_, best_thresh):
    print(f"  {cls}: {thr:.2f}")

# Test
model.load_state_dict(torch.load("best_model.pt"))
model.eval()
test_probs_list, test_true_list = [], []
with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.to(DEVICE)
        logits = model(xb)
        probs = torch.sigmoid(logits).cpu().numpy()
        test_probs_list.append(probs)
        test_true_list.append(yb.numpy())

test_probs = np.vstack(test_probs_list)
test_true  = np.vstack(test_true_list)
test_pred = (test_probs > best_thresh).astype(int)

print("Test Set Metrics")
print(f"Exact Match: {accuracy_score(test_true, test_pred):.4f}")
print(f"Micro F1-score: {f1_score(test_true, test_pred, average='micro'):.4f}")
print(f"Macro F1-score: {f1_score(test_true, test_pred, average='macro'):.4f}")

rows = []
for i, cls in enumerate(mlb.classes_):
    tn, fp, fn, tp = confusion_matrix(test_true[:, i], test_pred[:, i], labels=[0, 1]).ravel()
    prec = precision_score(test_true[:, i], test_pred[:, i], zero_division=0)
    rec  = recall_score(test_true[:, i], test_pred[:, i], zero_division=0)
    f1   = f1_score(test_true[:, i], test_pred[:, i], zero_division=0)
    acc  = accuracy_score(test_true[:, i], test_pred[:, i])
    rows.append({"Class": cls, "TN": tn, "TP": tp, "FN": fn, "FP": fp,
                 "Accuracy": f"{acc:.3f}", "Precision": f"{prec:.3f}",
                 "Recall": f"{rec:.3f}", "F1": f"{f1:.3f}"})

df_report = pd.DataFrame(rows).set_index("Class")
print(df_report)

plt.figure()
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training & Validation Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("loss_curve.png", dpi=300)
plt.show()
