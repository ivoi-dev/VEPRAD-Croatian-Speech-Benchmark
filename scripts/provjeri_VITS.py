# -*- coding: utf-8 -*-
import os
import scipy.io.wavfile as wavfile

DATASET_DIR = r"M:\RESEARCH\VEPRAD\govornik_vits_spremno"
META_PATH = os.path.join(DATASET_DIR, "metadata.csv")
WAVS_DIR = os.path.join(DATASET_DIR, "wavs")
MAX_SEKUNDI = 12.0

durations = []
unique_chars = set()
filtered_rows = []

with open(META_PATH, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line or "|" not in line:
            continue
        stem, text = line.split("|", 1)
        wav_path = os.path.join(WAVS_DIR, stem + ".wav")
        if not os.path.exists(wav_path):
            continue

        sr, data = wavfile.read(wav_path)
        dur = len(data) / float(sr)
        durations.append((dur, stem, text))
        unique_chars.update(text)

        if 1.0 <= dur <= MAX_SEKUNDI:
            filtered_rows.append(f"{stem}|{text}")

filt_path = os.path.join(DATASET_DIR, "metadata_filtered.csv")
with open(filt_path, "w", encoding="utf-8") as f_out:
    f_out.write("\n".join(filtered_rows) + "\n")

filt_hours = sum(d for d, _, _ in durations if 1.0 <= d <= MAX_SEKUNDI) / 3600.0
print(f"Jedinstveni znakovi ({len(unique_chars)}): {''.join(sorted(unique_chars))}")
print(f"Spremljeno {len(filtered_rows)} zapisa ({filt_hours:.2f} h) u metadata_filtered.csv")
