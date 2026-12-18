# VEPRAD: Hrvatski govorni korpus za raspoznavanje i sintezu govora (ASR & TTS)

Ovaj repozitorij sadrži skripte, eksperimentalne rezultate i upute za rad s hrvatskim govornim korpusom **VEPRAD** (*Vremenske prognoze radio*), razvijenim na Sveučilištu u Rijeci. Materijali su namijenjeni istraživačima i studentima za pokretanje:
1. **Pripreme i normalizacije govornih podataka** (pretvaranje kodiranja, rezanje tišine, LJSpeech format).
2. **Neuronske sinteze hrvatskoga govora od nule** pomoću arhitekture **VITS** (*Coqui TTS*) na Google Colabu.
3. **Objektivne evaluacije razumljivosti govora (WER / CER)** pomoću modela `wav2vec 2.0` (`ParlaSpeech-HR`) i domenskog 3-gramskog jezičnog modela.

---

## Struktura repozitorija

```text
VEPRAD-Croatian-Speech-Benchmark/
├── scripts/
│   ├── cisti_i_pripremi_sinteza.py   # Pretvorba VEPRAD šumnika, čišćenje teksta i obrada WAV-a (22.050 Hz)
│   ├── provjeri_VITS.py              # Provjera znakova i filtriranje trajanja snimki (1.0 - 12.0 s)
│   ├── train_vits_veprad_colab.py    # Treniranje VITS modela od nule na Google Colabu (T4 GPU)
│   ├── eval_vits_asr.py              # Round-trip evaluacija sintetiziranog govora (WER / CER)
│   └── generiraj_grafove.py          # Crtanje grafova (N-grami, Zipf, Perpleksnost, WER)
├── sample_data/                      # Uzorak (5 rečenica) za brzo testiranje skripti
├── results/                          # Tablice rezultata (CSV) i grafovi (300 DPI)
├── .gitignore
└── README.md
```

---

## Preuzimanje skupa podataka za vježbe

Cjeloviti korpus VEPRAD dostupan je za akademska istraživanja na zahtjev (Sveučilište u Rijeci / HR-CLARIN). Za potrebe laboratorijskih vježbi iz sinteze govora pripremljen je jednogovornički studijski podskup (`sm04`, 2.247 izgovora, ~2,51 h govora).

Studenti mogu preuzeti pripremljenu arhivu izravno u Google Colab okruženje pokretanjem sljedeće naredbe:

```python
!pip install -q gdown
!gdown <OVDJE_UPIŠI_ID_DATOTEKE_S_GOOGLE_DRIVEA> -O govornik_vits_spremno.zip
!unzip -oq govornik_vits_spremno.zip -d /content/
```

---

## Upute za studente: Kako pokrenuti učenje VITS modela od početka

### Korak 1: Lokalna priprema podataka (opcionalno, ako krećete od sirovih snimki)
Ako radite sa sirovom mapom govornika (`.wav`, `.txt`, `.lab`):
1. Instalirajte potrebne biblioteke:
   ```bash
   pip install numpy scipy librosa
   ```
2. Pokrenite skriptu za normalizaciju teksta (pretvara stare VEPRAD znakove `^ ~ ` { } #` u UTF-8 `ć č ž š đ dž`) i audio zapisa (`22.050 Hz`, 16-bit PCM mono):
   ```bash
   python scripts/cisti_i_pripremi_sinteza.py
   ```
3. Filtrirajte snimke optimalnog trajanja (`1,0 – 12,0 s`) za stabilan rad na GPU-u:
   ```bash
   python scripts/provjeri_VITS.py
   ```

### Korak 2: Postavljanje Google Colaba (T4 GPU)
1. Otvorite [Google Colab](https://google.com) i stvorite novu bilježnicu (*New Notebook*).
2. U izborniku odaberite **Vrijeme izvođenja → Promijeni vrstu vremena izvođenja → T4 GPU → Spremi**.
3. U prvoj ćeliji spojite Google Drive (gdje će se spremati kontrolne točke modela), instalirajte `coqui-tts` i preuzmite podatke:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')

   !pip install -q coqui-tts gdown
   !gdown <OVDJE_UPIŠI_ID_DATOTEKE_S_GOOGLE_DRIVEA> -O govornik_vits_spremno.zip
   !unzip -oq govornik_vits_spremno.zip -d /content/
   ```

### Korak 3: Pokretanje treniranja od nule (Korak 0)
U drugoj ćeliji pokrenite skriptu `scripts/train_vits_veprad_colab.py`. Model (83,04 milijuna parametara) uči izravno na hrvatskim grafemima (`use_phonemes=False`) i automatski sprema najnoviju kontrolnu točku na vaš Google Drive svakih 2.500 koraka (`save_n_checkpoints=1`).

### Korak 4: Nastavak treniranja nakon prekida sesije (*Resume Training*)
Besplatni Google Colab prekida sesiju nakon nekoliko sati rada. Za nastavak učenja u novoj sesiji (nakon ponovnog pokretanja Koraka 2 i obnove `metadata_ljspeech.csv`), pokrenite:

```python
!python -m TTS.bin.train_tts --continue_path /content/drive/MyDrive/veprad_vits_out/<NAZIV_MAPE_MODELA>
```

### Korak 5: Generiranje govora i evaluacija razumljivosti (WER / CER)
Nakon 20.000+ koraka treniranja pokrenite `scripts/eval_vits_asr.py` (radi i na običnom CPU-u) kako biste sintetizirali probne rečenice i izmjerili stopu pogreške na razini riječi (WER) i znakova (CER).

---

## Referentni rezultati na korpusu VEPRAD

| Eksperiment / Sustav | Uzorak (N) | Greedy CTC WER | + VEPRAD 3g LM WER | Rel. promjena WER |
| :--- | :---: | :---: | :---: | :---: |
| **ASR: Prirodni govor – Muški (`m10`–`m11`)** | 437 | 40,05 % | **36,71 %** | -8,33 % |
| **ASR: Prirodni govor – Ženski (`z13`–`z14`)** | 65 | 19,22 % | **17,53 %** | -8,79 % |
| **ASR: Prirodni govor – Ukupno (*Held-Out*)** | **502** | **37,38 %** | **34,26 %** | **-8,36 %** |
| **TTS: Opći model bez prilagodbe (`SpeechT5-HR`)** | 60 | 64,39 % | **59,12 %** | -8,18 % |

---

## Citiranje

Ako koristite ove skripte ili referentne rezultate u svom radu, molimo navedite:
* Martinčić-Ipšić, S., & Ipšić, I. (2004). *Croatian weather forecast speech recognition*. Proceedings of the 26th International Conference on Information Technology Interfaces (ITI), 421–426.
* Kim, J., Kong, J., & Son, J. (2021). *Conditional variational autoencoder with adversarial learning for end-to-end text-to-speech (VITS)*. ICML 2021, PMLR 139:5530–5540.
