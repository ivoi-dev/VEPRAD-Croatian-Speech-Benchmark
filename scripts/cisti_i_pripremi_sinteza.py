# -*- coding: utf-8 -*-
import os
import re
import glob
import numpy as np
import librosa
import scipy.io.wavfile as wavfile

SOURCE_DIR = r"M:\RESEARCH\VEPRAD\sm04"
OUT_DIR = r"M:\RESEARCH\VEPRAD\govornik_vits_spremno"
TARGET_SR = 22050

WAVS_OUT = os.path.join(OUT_DIR, "wavs")
TXTS_OUT = os.path.join(OUT_DIR, "txt_utf8")
os.makedirs(WAVS_OUT, exist_ok=True)
os.makedirs(TXTS_OUT, exist_ok=True)

cro_map = str.maketrans({
    '^': '\u0107', '~': '\u010d', '`': '\u017e', '{': '\u0161', '}': '\u0111', '#': 'd\u017e',
    '@': '\u017d', '[': '\u0160', ']': '\u0106', '\\': '\u0110', '|': '\u010c'
})

def clean_veprad_text(raw_text):
    txt = raw_text.translate(cro_map).lower()
    txt = re.sub(r'<[^>]+>', ' ', txt)
    txt = re.sub(r'[^a-z\u010d\u0107\u017e\u0161\u0111\s]', ' ', txt)
    return re.sub(r'\s+', ' ', txt).strip()

wav_files = sorted(glob.glob(os.path.join(SOURCE_DIR, "*.wav")))
metadata_rows = []
paired_count = 0
total_sec = 0.0

for wav_path in wav_files:
    stem = os.path.splitext(os.path.basename(wav_path))[0]
    txt_path = os.path.join(SOURCE_DIR, stem + ".txt")
    if not os.path.exists(txt_path):
        continue

    with open(txt_path, "rb") as f:
        clean_txt = clean_veprad_text(f.read().decode("cp1250", errors="ignore"))
    if not clean_txt:
        continue

    y, _ = librosa.load(wav_path, sr=TARGET_SR, mono=True)
    y_trim, _ = librosa.effects.trim(y, top_db=35)
    pad = np.zeros(int(0.1 * TARGET_SR), dtype=np.float32)
    y_final = np.concatenate([pad, y_trim, pad])
    peak = np.max(np.abs(y_final))
    if peak > 0:
        y_final = y_final / peak * 0.89

    wavfile.write(os.path.join(WAVS_OUT, stem + ".wav"), rate=TARGET_SR, data=np.int16(y_final * 32767))
    with open(os.path.join(TXTS_OUT, stem + ".txt"), "w", encoding="utf-8") as f_txt:
        f_txt.write(clean_txt + "\n")

    metadata_rows.append(f"{stem}|{clean_txt}")
    total_sec += len(y_final) / TARGET_SR
    paired_count += 1

with open(os.path.join(OUT_DIR, "metadata.csv"), "w", encoding="utf-8") as f_meta:
    f_meta.write("\n".join(metadata_rows) + "\n")

print(f"Upareno: {paired_count} snimki ({total_sec/3600:.2f} h) u {OUT_DIR}")
