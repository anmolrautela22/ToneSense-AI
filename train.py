"""ToneSense AI v2 - train a speech emotion classifier from scratch.

What changed from v1 (live voice was always predicted "calm"):
- 3-second loudest-window clips instead of 4 seconds padded with silence,
  so a short angry sentence is not half silence.
- Fixed-reference dB (ref=1.0) instead of per-clip ref=np.max, so the
  loudness dynamics inside a clip survive instead of being normalised away.
- Three input channels: log-mel + delta + delta-delta. The delta channels
  show how pitch/energy *changes* over time, which is where anger lives.
- Waveform augmentation for training actors only: mic gain changes, room
  noise, muffled-mic low-pass filtering, speaking-speed changes and random
  silence placement. This simulates a real laptop microphone instead of a
  recording studio.
- Attention pooling in the BiGRU model: it learns to focus on the most
  emotional frames instead of averaging silence and speech equally.

Plain-words summary:
- Every recording becomes a mel spectrogram (voice as a picture).
- Actors are split so test voices were never heard in training:
  train = actors 1-16, validation = 17-20, test = 21-24.
- Two models are trained and compared honestly:
  1) CNN only        - reads the picture
  2) CNN + BiGRU     - reads the picture, then reads it over time
- The model with the better validation macro-F1 is tested once,
  and its weights, metrics and confusion matrix are saved.
"""

import glob
import json
import os
import random
import time

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset

# ----------------------------- settings -----------------------------
SEED = 42
SAMPLE_RATE = 16000
DURATION = 3.0  # seconds; loudest window, less silence padding than v1
N_MELS = 64
BATCH_SIZE = 32
EPOCHS = 70
PATIENCE = 14  # stop if validation macro-F1 does not improve for this long
LEARNING_RATE = 1e-3
AUG_COPIES = 2  # augmented copies per training clip (train actors only)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EMOTIONS = [
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgust",
    "surprised",
]
EMOTION_CODE = {f"{i + 1:02d}": i for i in range(len(EMOTIONS))}

TRAIN_ACTORS = set(range(1, 17))       # 1-16
VAL_ACTORS = set(range(17, 21))        # 17-20
TEST_ACTORS = set(range(21, 25))       # 21-24

CACHE_PATH = "data/features_cache_v2.npz"


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------- audio -> features -----------------------------
def parse_filename(path):
    parts = os.path.basename(path).replace(".wav", "").split("-")
    label = EMOTION_CODE[parts[2]]
    actor = int(parts[6])
    return label, actor


def fit_duration(audio, rng=None):
    """Crop the loudest DURATION window, or pad short clips with silence.

    Training augmentation passes an rng so the silence can sit at a random
    offset; validation/test/app always use the centred, deterministic path.
    """
    target_len = int(SAMPLE_RATE * DURATION)
    if len(audio) > target_len:
        # Loudest window: slide a window over frame energies.
        frame = SAMPLE_RATE // 10  # 0.1 s frames
        n_frames = len(audio) // frame
        energy = np.array(
            [np.mean(audio[i * frame:(i + 1) * frame] ** 2) for i in range(n_frames)]
        )
        window_frames = target_len // frame
        if n_frames > window_frames:
            window_energy = np.convolve(
                energy, np.ones(window_frames), mode="valid"
            )
            start = int(np.argmax(window_energy)) * frame
        else:
            start = (len(audio) - target_len) // 2
        start = min(start, len(audio) - target_len)
        return audio[start:start + target_len]
    if len(audio) < target_len:
        pad = target_len - len(audio)
        left = int(rng.integers(0, pad + 1)) if rng is not None else pad // 2
        return np.pad(audio, (left, pad - left))
    return audio


def waveform_to_features(audio):
    """Fixed-length waveform -> (3, n_mels, time) log-mel + delta + delta2."""
    mel = librosa.feature.melspectrogram(
        y=audio, sr=SAMPLE_RATE, n_fft=1024, hop_length=512, n_mels=N_MELS
    )
    # Fixed reference: relative loudness dynamics inside the clip survive.
    mel_db = librosa.power_to_db(mel, ref=1.0, top_db=80).astype(np.float32)
    delta = librosa.feature.delta(mel_db).astype(np.float32)
    delta2 = librosa.feature.delta(mel_db, order=2).astype(np.float32)
    return np.stack([mel_db, delta, delta2])


def load_waveform(path):
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    audio, _ = librosa.effects.trim(audio, top_db=30)
    return audio.astype(np.float32)


def augment_waveform(audio, rng):
    """Simulate a real microphone / room / speaker. Training clips only."""
    audio = audio.copy()

    # Speaking speed (also shifts pitch a little, like a different speaker).
    if rng.random() < 0.7:
        factor = rng.uniform(0.9, 1.1)
        new_len = max(1, int(len(audio) / factor))
        audio = np.interp(
            np.linspace(0, len(audio) - 1, new_len),
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)

    audio = fit_duration(audio, rng=rng)

    # Muffled laptop mic: simple one-pole low-pass filter.
    if rng.random() < 0.5:
        from scipy.signal import lfilter

        alpha = rng.uniform(0.35, 0.85)
        audio = lfilter([alpha], [1.0, -(1.0 - alpha)], audio).astype(np.float32)

    # Room / fan noise across the whole clip, silence included.
    if rng.random() < 0.7:
        speech_rms = float(np.sqrt(np.mean(audio ** 2)) + 1e-9)
        snr_db = rng.uniform(12, 30)
        noise_rms = speech_rms / (10 ** (snr_db / 20))
        audio = audio + rng.normal(0, noise_rms, len(audio)).astype(np.float32)

    # Microphone gain: quiet far-away voice to loud close voice.
    gain_db = rng.uniform(-15, 3)
    audio = audio * (10 ** (gain_db / 20))
    return np.clip(audio, -1.0, 1.0).astype(np.float32)


def build_features():
    """Compute base + augmented spectrograms once and cache them."""
    if os.path.exists(CACHE_PATH):
        data = np.load(CACHE_PATH)
        print("Loaded cached v2 features:", data["X"].shape)
        return data["X"], data["y"], data["actors"], data["augmented"]

    files = sorted(glob.glob("data/ravdess/**/*.wav", recursive=True))
    if not files:
        raise SystemExit("No .wav files found under data/ravdess - extract the dataset first.")

    print(f"Computing v2 spectrograms for {len(files)} clips (first run only)...")
    print(f"Plus {AUG_COPIES} augmented copies of each training clip.")
    start = time.time()
    rng = np.random.default_rng(SEED)
    X, y, actors, augmented = [], [], [], []
    for i, path in enumerate(files, 1):
        label, actor = parse_filename(path)
        waveform = load_waveform(path)
        X.append(waveform_to_features(fit_duration(waveform)))
        y.append(label)
        actors.append(actor)
        augmented.append(0)
        if actor in TRAIN_ACTORS:
            for _ in range(AUG_COPIES):
                X.append(waveform_to_features(augment_waveform(waveform, rng)))
                y.append(label)
                actors.append(actor)
                augmented.append(1)
        if i % 240 == 0:
            print(f"  {i}/{len(files)} source clips done")

    X = np.stack(X)
    y = np.array(y)
    actors = np.array(actors)
    augmented = np.array(augmented)
    np.savez_compressed(CACHE_PATH, X=X, y=y, actors=actors, augmented=augmented)
    print(f"Features ready in {time.time() - start:.0f}s, shape {X.shape}")
    return X, y, actors, augmented


class EmotionDataset(Dataset):
    def __init__(self, X, y, mean, std, augment=False):
        self.X = X
        self.y = y
        self.mean = mean  # shape (3, 1, 1), one value per channel
        self.std = std
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        spec = self.X[idx].copy()  # (3, n_mels, time)

        if self.augment:
            spec = self._augment(spec)

        spec = (spec - self.mean) / self.std
        return torch.tensor(spec), int(self.y[idx])

    @staticmethod
    def _augment(spec):
        """SpecAugment masks, applied identically to all three channels."""
        # Hide a random pitch band.
        if np.random.rand() < 0.5:
            width = np.random.randint(2, 10)
            start = np.random.randint(0, max(1, spec.shape[1] - width))
            spec[:, start:start + width, :] = spec.mean(axis=(1, 2), keepdims=True)
        # Hide a random time slice.
        if np.random.rand() < 0.5:
            width = np.random.randint(2, 16)
            start = np.random.randint(0, max(1, spec.shape[2] - width))
            spec[:, :, start:start + width] = spec.mean(axis=(1, 2), keepdims=True)
        # Shift in time (emotion can start a little earlier or later).
        if np.random.rand() < 0.5:
            spec = np.roll(spec, np.random.randint(-10, 11), axis=2)
        return spec


# ----------------------------- models -----------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )

    def forward(self, x):
        return self.net(x)


class CNNEmotion(nn.Module):
    """Reads the spectrogram picture and guesses the emotion."""

    def __init__(self, num_classes=8, in_channels=3):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(in_channels, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


class CNNGRUEmotion(nn.Module):
    """CNN reads the picture, BiGRU reads it over time, attention pools it."""

    def __init__(self, num_classes=8, in_channels=3):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(in_channels, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
        )
        # After 3 pools: freq 64->8, time ~94->11, channels 128.
        self.gru = nn.GRU(
            input_size=128 * 8,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = nn.Linear(256, 1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)                 # (batch, 128, freq, time)
        x = x.permute(0, 3, 1, 2)            # (batch, time, 128, freq)
        x = x.reshape(x.size(0), x.size(1), -1)
        out, _ = self.gru(x)                 # (batch, time, 256)
        weights = torch.softmax(self.attention(out), dim=1)  # (batch, time, 1)
        pooled = (out * weights).sum(dim=1)  # focus on emotional frames
        return self.classifier(pooled)


# ----------------------------- training -----------------------------
def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, all_true, all_pred = 0.0, [], []

    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        with torch.set_grad_enabled(training):
            logits = model(X)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * len(y)
        all_true.extend(y.cpu().numpy())
        all_pred.extend(logits.argmax(1).detach().cpu().numpy())

    macro_f1 = f1_score(all_true, all_pred, average="macro", zero_division=0)
    accuracy = accuracy_score(all_true, all_pred)
    return total_loss / len(loader.dataset), accuracy, macro_f1


def train_one_model(name, model, train_loader, val_loader, class_weights):
    print(f"\n===== Training {name} =====")
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_f1, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc, _ = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, criterion)
        scheduler.step()

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"epoch {epoch:3d} | train loss {train_loss:.3f} acc {train_acc:.3f} | "
                f"val loss {val_loss:.3f} acc {val_acc:.3f} macro-F1 {val_f1:.3f}"
            )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"Early stopping at epoch {epoch} (best val macro-F1 {best_f1:.3f})")
                break

    model.load_state_dict(best_state)
    print(f"{name}: best validation macro-F1 = {best_f1:.3f}")
    return model, best_f1


def evaluate(model, loader):
    model.eval()
    all_true, all_pred = [], []
    with torch.no_grad():
        for X, y in loader:
            logits = model(X.to(DEVICE))
            all_true.extend(y.numpy())
            all_pred.extend(logits.argmax(1).cpu().numpy())
    return np.array(all_true), np.array(all_pred)


def save_confusion_matrix(y_true, y_pred, path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 7))
    img = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(EMOTIONS)), EMOTIONS, rotation=45, ha="left")
    ax.set_yticks(range(len(EMOTIONS)), EMOTIONS)
    ax.set_xlabel("Predicted emotion")
    ax.set_ylabel("True emotion")
    ax.set_title("ToneSense AI v2 - confusion matrix (unseen test actors)")
    for i in range(len(EMOTIONS)):
        for j in range(len(EMOTIONS)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(img, ax=ax)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    set_seed()
    print("Device:", DEVICE)
    if DEVICE == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    X, y, actors, augmented = build_features()

    # Training uses base + augmented clips; validation/test stay clean and
    # unaugmented so the reported metrics remain honest and comparable to v1.
    train_mask = np.isin(actors, list(TRAIN_ACTORS))
    val_mask = np.isin(actors, list(VAL_ACTORS)) & (augmented == 0)
    test_mask = np.isin(actors, list(TEST_ACTORS)) & (augmented == 0)
    print(
        f"Train {train_mask.sum()} (incl. augmented) | "
        f"Val {val_mask.sum()} | Test {test_mask.sum()} clips"
    )

    # Per-channel normalisation from training data only.
    mean = X[train_mask].mean(axis=(0, 2, 3), keepdims=True)[0]  # (3, 1, 1)
    std = X[train_mask].std(axis=(0, 2, 3), keepdims=True)[0]
    print(f"Channel means={np.round(mean.flatten(), 2)} stds={np.round(std.flatten(), 2)}")

    train_ds = EmotionDataset(X[train_mask], y[train_mask], mean, std, augment=True)
    val_ds = EmotionDataset(X[val_mask], y[val_mask], mean, std)
    test_ds = EmotionDataset(X[test_mask], y[test_mask], mean, std)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    # Neutral has half the clips of other emotions, so weight classes fairly.
    # Count base clips only; augmented copies keep the same proportions.
    base_train = train_mask & (augmented == 0)
    counts = np.bincount(y[base_train], minlength=len(EMOTIONS)).astype(np.float32)
    class_weights = torch.tensor(counts.sum() / (len(counts) * counts)).to(DEVICE)

    results = {}
    trained = {}
    for name, model in [("CNN", CNNEmotion()), ("CNN+BiGRU", CNNGRUEmotion())]:
        set_seed()
        trained[name], val_f1 = train_one_model(
            name, model, train_loader, val_loader, class_weights
        )
        results[name] = {"val_macro_f1": round(float(val_f1), 4)}

    best_name = max(results, key=lambda n: results[n]["val_macro_f1"])
    print(f"\nBest model on validation: {best_name}")

    y_true, y_pred = evaluate(trained[best_name], test_loader)
    test_acc = accuracy_score(y_true, y_pred)
    test_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print("\nTEST (actors 21-24, never seen in training)")
    print(f"Accuracy: {test_acc:.3f} | Macro-F1: {test_f1:.3f}")
    print(classification_report(y_true, y_pred, target_names=EMOTIONS, zero_division=0))

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    torch.save(
        {
            "model_name": best_name,
            "state_dict": trained[best_name].state_dict(),
            "emotions": EMOTIONS,
            "mean": mean,
            "std": std,
            "sample_rate": SAMPLE_RATE,
            "duration": DURATION,
            "n_mels": N_MELS,
            "version": 2,
        },
        "models/best_model.pth",
    )
    save_confusion_matrix(y_true, y_pred, "results/confusion_matrix.png")

    results["best_model"] = best_name
    results["test_accuracy"] = round(float(test_acc), 4)
    results["test_macro_f1"] = round(float(test_f1), 4)
    results["version"] = 2
    with open("results/metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nSaved: models/best_model.pth")
    print("Saved: results/confusion_matrix.png")
    print("Saved: results/metrics.json")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
