# ToneSense AI

Speech emotion recognition, trained from scratch. Record or upload a voice
clip and the model predicts one of eight emotions: neutral, calm, happy,
sad, angry, fearful, disgust, or surprised.

Most voice assistants understand *what* you say. ToneSense looks at *how*
you say it. There is no pretrained audio model and no external AI API
behind this — the network is trained from random weights on RAVDESS.

## How it works

1. **Voice to picture.** Each clip is trimmed and cropped to its loudest
   3 seconds, then converted to a log-mel spectrogram (64 mel bands,
   16 kHz). The network gets three channels: the spectrogram plus its
   delta and delta-delta, which show how pitch and energy change over
   time. Loudness is kept on a fixed dB reference, so a shout and a
   whisper do not look identical.
2. **Speaker-independent split.** RAVDESS actors 1–16 train, 17–20
   validate, 21–24 test. Test voices are never heard during training, so
   the model cannot cheat by recognising a person instead of an emotion.
   Odd actor IDs are male and even IDs female, so every split is
   gender-balanced.
3. **Two models, compared honestly.**
   - **CNN** — reads the spectrogram picture.
   - **CNN + BiGRU** — CNN reads the picture, then a bidirectional GRU
     with attention pooling reads it over time, learning to focus on the
     most emotional frames.
   The model with the better validation macro-F1 is selected and tested
   once.
4. **Augmentation for real microphones.** Training clips get extra copies
   with mic gain changes, room noise, muffled-mic low-pass filtering,
   speaking-speed changes, random silence placement, and SpecAugment
   masking. This came from a real failure: v1 recognised angry RAVDESS
   clips but called my own live angry voice "calm", because a laptop mic
   in a hostel room does not sound like a recording studio.
5. **Class weighting.** Neutral has half the clips of the other emotions
   (96 vs 192), so the loss weights classes inversely to their frequency.

## Dataset

[RAVDESS](https://zenodo.org/records/1188976) speech audio: 1,440
recordings, 24 professional actors, 8 emotions (Livingstone & Russo,
2018; CC BY-NC-SA 4.0). The dataset is not redistributed here; download
`Audio_Speech_Actors_01-24.zip` from the source and extract it to
`data/ravdess/`.

## Results

| Model | Validation macro-F1 |
|---|---|
| CNN | 0.600 |
| CNN + BiGRU | **0.606** |

**Test set (actors 21–24, unseen speakers):** accuracy **0.679**,
macro-F1 **0.668**, using the selected CNN + BiGRU model.

This is v2. The first version scored 0.642 accuracy / 0.620 macro-F1 on
the same test split, but failed on a real laptop microphone, so v2 added
the loudest-window crop, delta channels, and real-mic augmentation
described above and improved both test numbers.

Random-split tutorials on RAVDESS often report 85–90% accuracy, but that
leaks speaker identity between train and test. These numbers are
speaker-independent, which makes them lower and honest.

## Run it

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python explore_data.py   # sanity-check the dataset
python train.py          # optional: retrain CNN and CNN+BiGRU from scratch
streamlit run app.py     # open the demo in your browser
```

The trained v2 weights (`models/best_model.pth`, 4.6 MB) are included, so
the demo runs without retraining. Training metrics are in
`results/metrics.json`.

For live recording, speak for a full 3 seconds close to the mic. Very
short clips get padded with silence and are much harder for the model.

## Limitations

- RAVDESS is acted emotion from North American English speakers in a
  studio. Real voices, other accents, and noisy rooms perform worse.
- The model estimates how a voice *sounds*, not how a person truly
  feels. It should not be used to make decisions about people.
- Calm vs neutral and happy vs surprised are genuinely similar and are
  the most common confusions.

## Next step

A multimodal version: pitch contours and transcript words fused with the
audio model. RAVDESS cannot train the word branch (every actor says the
same two sentences), so that needs a dataset like MELD, with an ablation
table comparing audio-only, text-only, and fused models.

## Tech stack

Python 3.12 · PyTorch (CUDA) · librosa · scikit-learn · Streamlit ·
trained on an RTX 3050 6GB
