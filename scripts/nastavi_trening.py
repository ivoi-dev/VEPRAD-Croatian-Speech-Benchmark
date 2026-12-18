import os
import json

DATASET_PATH = "/content/govornik_vits_spremno"
RUN_DIR = "/content/drive/MyDrive/veprad_vits_out/vits_veprad_hr-December-15-2026_09+33AM-0000000"

in_meta = os.path.join(DATASET_PATH, "metadata_filtered.csv")
out_meta = os.path.join(DATASET_PATH, "metadata_ljspeech.csv")
with open(in_meta, "r", encoding="utf-8") as fin, open(out_meta, "w", encoding="utf-8") as fout:
    for line in fin:
        parts = line.strip().split("|")
        if len(parts) == 2:
            fout.write(f"{parts[0]}|{parts[1]}|{parts[1]}\n")
        elif len(parts) >= 3:
            fout.write(line)

cfg_path = os.path.join(RUN_DIR, "config.json")
with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = json.load(f)
cfg["save_n_checkpoints"] = 1
cfg["save_step"] = 2500
with open(cfg_path, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=4)

!python -m TTS.bin.train_tts --continue_path "{RUN_DIR}"
