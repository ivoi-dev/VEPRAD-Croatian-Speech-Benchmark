import os
import torch
from trainer import Trainer, TrainerArgs
from TTS.config.shared_configs import BaseDatasetConfig, BaseAudioConfig
from TTS.tts.configs.shared_configs import CharactersConfig
from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.models.vits import Vits
from TTS.tts.datasets import load_tts_samples

print("CUDA aktivan:", torch.cuda.is_available(), "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NEMA GPU-a")
assert torch.cuda.is_available(), "Prvo ukljuci T4 GPU!"

DATASET_PATH = "/content/govornik_vits_spremno"
OUTPUT_PATH = "/content/drive/MyDrive/veprad_vits_out"
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Pretvorba 2 stupca (id|tekst) u 3 stupca (id|tekst|tekst) za LJSpeech formatter
in_meta = os.path.join(DATASET_PATH, "metadata_filtered.csv")
out_meta = os.path.join(DATASET_PATH, "metadata_ljspeech.csv")
with open(in_meta, "r", encoding="utf-8") as fin, open(out_meta, "w", encoding="utf-8") as fout:
    for line in fin:
        parts = line.strip().split("|")
        if len(parts) == 2:
            fout.write(f"{parts[0]}|{parts[1]}|{parts[1]}\n")
        elif len(parts) >= 3:
            fout.write(line)

dataset_config = BaseDatasetConfig(
    formatter="ljspeech",
    meta_file_train="metadata_ljspeech.csv",
    path=DATASET_PATH
)

audio_config = BaseAudioConfig(
    sample_rate=22050,
    win_length=1024,
    hop_length=256,
    num_mels=80,
    mel_fmin=0,
    mel_fmax=None
)

characters_config = CharactersConfig(
    characters_class="TTS.tts.utils.text.characters.Graphemes",
    pad="<PAD>",
    eos="<EOS>",
    bos="<BOS>",
    blank="<BLNK>",
    characters="abc\u010d\u0107d\u0111efghijklmnoprs\u0161tuvz\u017e",
    punctuations=".,!?- ",
)

config = VitsConfig(
    audio=audio_config,
    run_name="vits_veprad_hr",
    batch_size=16,
    eval_batch_size=8,
    num_loader_workers=2,
    epochs=1000,
    save_step=2500,
    save_n_checkpoints=1,
    print_step=10,
    mixed_precision=True,
    text_cleaner="basic_cleaners",
    use_phonemes=False,
    characters=characters_config,
    output_path=OUTPUT_PATH,
    datasets=[dataset_config],
)

train_samples, eval_samples = load_tts_samples(
    config,
    eval_split=True,
    eval_split_size=0.05
)

model = Vits(config)

trainer = Trainer(
    TrainerArgs(),
    config,
    OUTPUT_PATH,
    model=model,
    train_samples=train_samples,
    eval_samples=eval_samples
)
print("Pokrecem VITS treniranje...")
trainer.fit()
