"""ToneSense AI - Checkpoint 2: look at the data before building anything.

What this script does, in plain words:
1. Checks that PyTorch can see the GPU.
2. Finds all 1,440 RAVDESS recordings.
3. Reads the emotion and actor from each filename.
4. Counts how many clips exist per emotion.
5. Saves one picture comparing a happy voice vs a sad voice
   (the mel spectrogram = voice turned into a picture).
"""

import glob
import os
from collections import Counter

import librosa
import matplotlib.pyplot as plt
import numpy as np
import torch

# --- 1. Is the GPU visible? ---
print("PyTorch version:", torch.__version__)
print("GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))

# --- 2. Find every recording ---
files = sorted(glob.glob("data/ravdess/**/*.wav", recursive=True))
print("\nTotal recordings found:", len(files))

# --- 3. The filename IS the label ---
# Example: 03-01-05-01-01-01-12.wav
# position 3 (index 2) = emotion code, last position (index 6) = actor id
EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}


def parse_filename(path):
    parts = os.path.basename(path).replace(".wav", "").split("-")
    emotion = EMOTIONS[parts[2]]
    actor = int(parts[6])
    return emotion, actor


records = [(path, *parse_filename(path)) for path in files]

# --- 4. How many clips per emotion? ---
counts = Counter(emotion for _, emotion, _ in records)
print("\nClips per emotion:")
for emotion in EMOTIONS.values():
    print(f"  {emotion:10s} {counts[emotion]}")

actors = sorted({actor for _, _, actor in records})
print("\nActors found:", len(actors), actors)

# --- 5. Voice -> picture: happy vs sad ---
def mel_picture(path):
    audio, sr = librosa.load(path, sr=22050)
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=64)
    return librosa.power_to_db(mel, ref=np.max)


happy_path = next(p for p, e, _ in records if e == "happy")
sad_path = next(p for p, e, _ in records if e == "sad")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, path, title in [
    (axes[0], happy_path, "Happy voice"),
    (axes[1], sad_path, "Sad voice"),
]:
    img = ax.imshow(mel_picture(path), origin="lower", aspect="auto", cmap="magma")
    ax.set_title(title)
    ax.set_xlabel("Time ->")
    ax.set_ylabel("Pitch (low to high) ->")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")

plt.tight_layout()
plt.savefig("spectrogram_example.png", dpi=150)
print("\nSaved picture: spectrogram_example.png")
print("Open it and compare the two patterns. That difference is what")
print("the neural network will learn to recognise.")
