"""ToneSense - speech emotion recognition demo.

I trained the model from scratch on RAVDESS (acted speech, 24 actors).
This page just runs it: record or upload a clip and it prints the
emotion it thinks it heard, with the full probability list.

Run with:  streamlit run app.py

Note: for live recording, speak for a full 3 seconds close to the mic.
Very short clips get padded with silence and the model struggles.
"""

import io

import librosa
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

from train import CNNEmotion, CNNGRUEmotion, fit_duration, waveform_to_features

st.set_page_config(page_title="ToneSense", layout="centered")

# Plain, paper-like styling. One accent colour, no gradients.
st.markdown(
    """
    <style>
      /* Black page, forced fully so the theme cannot leave dark text on it. */
      :root { color-scheme: dark; }
      .stApp { background-color: #000000 !important; color: #ece7dd !important; }
      .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label,
      .stApp span, .stApp li, .stApp td, .stApp div {
        color: #ece7dd !important;
      }
      [data-testid="stHeader"] { background: #000000 !important; }
      [data-testid="stFileUploaderDropzone"],
      [data-testid="stAudioInput"] {
        background-color: #111110 !important;
        border: 1px solid #33302a !important;
      }
      [data-testid="stFileUploaderDropzone"] button {
        background-color: #ece7dd !important; color: #000000 !important;
        border: none !important;
      }
      [data-testid="stFileUploaderDropzone"] button span,
      [data-testid="stFileUploaderDropzone"] button div {
        color: #000000 !important;
      }
      .block-container { max-width: 760px; padding-top: 2.2rem; }
      h1 { font-family: Georgia, 'Times New Roman', serif; font-weight: 600;
           letter-spacing: -0.01em; margin-bottom: 0.1rem; }
      .byline { color: #a49c8f !important; font-size: 0.92rem; margin-bottom: 0.4rem; }
      .rule { border: none; border-top: 1px solid #2e2b26; margin: 0.9rem 0 1.1rem; }
      .small { color: #b8b1a4 !important; font-size: 0.88rem; line-height: 1.5; }
      .result-label { color: #a49c8f !important; font-size: 0.8rem; text-transform: uppercase;
                      letter-spacing: 0.08em; margin-top: 1.4rem; }
      .result { font-family: Georgia, 'Times New Roman', serif; font-size: 2.4rem;
                line-height: 1.1; margin: 0.15rem 0 0.2rem; }
      table.probs { width: 100%; border-collapse: collapse; margin: 0.8rem 0 0.4rem;
                    font-size: 0.95rem; }
      table.probs td { padding: 0.32rem 0.4rem 0.32rem 0; vertical-align: middle; }
      table.probs td.name { width: 130px; }
      table.probs td.pct { width: 64px; text-align: right; color: #b8b1a4 !important;
                           font-variant-numeric: tabular-nums; }
      .bar-track { background: #26231f; height: 8px; width: 100%; }
      .bar-fill { background: #c98a4b; height: 8px; }
      .bar-fill.top { background: #7fb3a3; }
      footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    checkpoint = torch.load(
        "models/best_model.pth", map_location="cpu", weights_only=False
    )
    if checkpoint["model_name"] == "CNN+BiGRU":
        model = CNNGRUEmotion(num_classes=len(checkpoint["emotions"]))
    else:
        model = CNNEmotion(num_classes=len(checkpoint["emotions"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def audio_bytes_to_features(audio_bytes, checkpoint):
    """Same preprocessing as training. If these drift apart, accuracy drops."""
    sr = checkpoint["sample_rate"]
    audio, _ = librosa.load(io.BytesIO(audio_bytes), sr=sr, mono=True)
    audio, _ = librosa.effects.trim(audio, top_db=30)
    audio = fit_duration(audio.astype(np.float32))
    return waveform_to_features(audio)  # (3, n_mels, time)


def predict(audio_bytes, model, checkpoint):
    features = audio_bytes_to_features(audio_bytes, checkpoint)
    mean = np.asarray(checkpoint["mean"], dtype=np.float32)
    std = np.asarray(checkpoint["std"], dtype=np.float32)
    normalised = (features - mean) / std
    tensor = torch.tensor(normalised).unsqueeze(0)  # add batch dimension
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0].numpy()
    return features[0], probabilities  # mel spectrogram + probabilities


st.title("ToneSense")
st.markdown(
    '<div class="byline">Speech emotion recognition, trained from scratch '
    "on RAVDESS &middot; Anmol Rautela, NIT Silchar</div>",
    unsafe_allow_html=True,
)
st.markdown('<hr class="rule">', unsafe_allow_html=True)

try:
    model, checkpoint = load_model()
except FileNotFoundError:
    st.error("No trained model found at models/best_model.pth. Run python train.py first.")
    st.stop()

st.markdown(
    f'<div class="small">Model loaded: <b>{checkpoint["model_name"]}</b>. '
    "It listens to tone, not words &mdash; the training actors all said the "
    "same two sentences in different emotions.</div>",
    unsafe_allow_html=True,
)

mode = st.radio("Input", ["Record", "Upload a file"], horizontal=True)

audio_source = None
if mode == "Record":
    audio_source = st.audio_input(
        "Record about 3 seconds, close to the mic. "
        "Try the same sentence happy, then angry, then sad."
    )
else:
    audio_source = st.file_uploader(
        "Upload a voice clip (.wav works best)", type=["wav", "mp3", "ogg", "m4a"]
    )

if audio_source is None:
    st.markdown(
        '<div class="small">Nothing to predict yet. Record or upload a clip above.</div>',
        unsafe_allow_html=True,
    )
else:
    audio_bytes = audio_source.getvalue()
    st.audio(audio_bytes)

    mel_db, probabilities = predict(audio_bytes, model, checkpoint)
    emotions = checkpoint["emotions"]
    best = int(np.argmax(probabilities))

    st.markdown('<div class="result-label">It sounds</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="result">{emotions[best]}</div>'
        f'<div class="small">{probabilities[best] * 100:.1f}% of the '
        "probability sits on this one emotion. The rest is below.</div>",
        unsafe_allow_html=True,
    )

    rows = []
    for rank, idx in enumerate(np.argsort(probabilities)[::-1]):
        pct = probabilities[idx] * 100
        fill_class = "bar-fill top" if rank == 0 else "bar-fill"
        rows.append(
            f'<tr><td class="name">{emotions[idx]}</td>'
            f'<td><div class="bar-track">'
            f'<div class="{fill_class}" style="width:{pct:.1f}%"></div>'
            f'</div></td><td class="pct">{pct:.1f}%</td></tr>'
        )
    st.markdown(
        '<table class="probs">' + "".join(rows) + "</table>",
        unsafe_allow_html=True,
    )

    st.markdown("#### What the model actually sees")
    st.markdown(
        '<div class="small">Your voice turned into a picture (log-mel '
        "spectrogram). Left to right is time, bottom to top is pitch. "
        "This is the input to the network, nothing fancier.</div>",
        unsafe_allow_html=True,
    )
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    fig.patch.set_facecolor("#000000")
    ax.set_facecolor("#000000")
    img = ax.imshow(mel_db, origin="lower", aspect="auto", cmap="cividis")
    ax.set_xlabel("time (frames)", fontsize=9, color="#b8b1a4")
    ax.set_ylabel("mel bands", fontsize=9, color="#b8b1a4")
    ax.tick_params(labelsize=8, colors="#b8b1a4")
    for spine in ax.spines.values():
        spine.set_color("#33302a")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    colourbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
    colourbar.ax.tick_params(labelsize=8, colors="#b8b1a4")
    colourbar.outline.set_edgecolor("#33302a")
    fig.tight_layout()
    st.pyplot(fig)
