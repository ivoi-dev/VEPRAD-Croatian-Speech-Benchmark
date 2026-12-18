import os, glob, re, torch, librosa
from TTS.api import TTS
from IPython.display import Audio, display
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from jiwer import wer, cer

RUN_DIR = "/content/drive/MyDrive/veprad_vits_out/vits_veprad_hr-December-15-2026_09+33AM-0000000"
ckpts = sorted(glob.glob(f"{RUN_DIR}/checkpoint_*.pth"), key=os.path.getmtime)
model_path = ckpts[-1] if ckpts else f"{RUN_DIR}/best_model.pth"
print("Koristim model:", os.path.basename(model_path))

tts = TTS(model_path=model_path, config_path=f"{RUN_DIR}/config.json", gpu=False)
tts.synthesizer.tts_model.noise_scale = 0.333
tts.synthesizer.tts_model.noise_scale_w = 0.4

# 1. Probno slusanje
tts.tts_to_file(
    text="dobar vam dan poštovane slušateljice i poštovani slušatelji vremenska prognoza za sutra na sjevernom jadranu umjerena i jaka bura",
    file_path="/content/sm04_test.wav"
)
display(Audio("/content/sm04_test.wav", autoplay=False))

# 2. Objektivna ASR evaluacija razumljivosti (WER / CER)
ASR_ID = "classla/wav2vec2-large-slavic-parlaspeech-hr"
asr_proc = Wav2Vec2Processor.from_pretrained(ASR_ID)
asr_model = Wav2Vec2ForCTC.from_pretrained(ASR_ID).eval()

eval_sents = [
    "vremenska prognoza za sutra na sjevernom jadranu umjerena i jaka bura",
    "najviša dnevna temperatura zraka od dvadeset dva do dvadeset sedam stupnjeva",
    "more malo do umjereno valovito vidljivost deset do dvadeset kilometara",
    "u unutrašnjosti ujutro mjestimice magla ili niski oblaci",
    "na južnom jadranu umjereno do jako jugo s olujnim udarima",
    "izvještaj pomorskog meteorološkog centra split državnog hidrometeorološkog zavoda",
    "biometeorološka prognoza za sutra uvjeti će biti razmjerno povoljni",
    "u gorskom kotaru i lici ponegdje kratkotrajan pljusak s grmljavinom",
    "vjetar uglavnom slab zapadni i sjeverozapadni",
    "dobar vam dan poštovane slušateljice i poštovani slušatelji"
]

refs, hyps = [], []
for i, txt in enumerate(eval_sents, 1):
    wav_f = f"/content/eval_vits_{i:02d}.wav"
    tts.tts_to_file(text=txt, file_path=wav_f)
    speech, _ = librosa.load(wav_f, sr=16000)
    inputs = asr_proc(speech, sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = asr_model(inputs.input_values).logits
    pred = re.sub(r'\s+', ' ', asr_proc.decode(logits.argmax(dim=-1)).lower()).strip()
    refs.append(txt)
    hyps.append(pred)

print(f"VITS (sm04) -> wav2vec 2.0: WER = {wer(refs, hyps)*100:.2f}% | CER = {cer(refs, hyps)*100:.2f}%")
