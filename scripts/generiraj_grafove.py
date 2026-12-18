# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt

# Fig 1: N-grami i Zipf
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)
orders = ['1-gram', '2-gram', '3-gram', '4-gram']
counts = [6750, 19051, 28460, 33551]
bars = ax1.bar(orders, counts, color=['#1B365D', '#2B5B84', '#3B82F6', '#0D9488'], width=0.55)
ax1.set_title('(a) Unique N-gram Types in VEPRAD', fontweight='bold')
ax1.set_ylabel('Unique Types')
ax1.set_ylim(0, 38500)
ax1.grid(axis='y', linestyle='--', alpha=0.4)
for b in bars:
    ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 700, f"{int(b.get_height()):,}", ha='center', fontsize=9, fontweight='bold')

ranks = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 40, 50])
freqs = np.array([7458, 5992, 5384, 4481, 3152, 2447, 2309, 2304, 1648, 1608, 1320, 1163, 1001, 867, 759, 615])
zipf_ideal = freqs[0] / ranks
ax2.loglog(ranks, freqs, 'o-', color='#1B365D', linewidth=2, markersize=5, label='VEPRAD Empirical')
ax2.loglog(ranks, zipf_ideal, '--', color='#DC2626', linewidth=1.8, label='Ideal Zipf (1/r)')
ax2.set_title('(b) Rank-Frequency Distribution (Log-Log)', fontweight='bold')
ax2.set_xlabel('Rank (log)')
ax2.set_ylabel('Frequency (log)')
ax2.grid(True, which='both', linestyle='--', alpha=0.35)
ax2.legend()
plt.tight_layout()
plt.savefig('Fig1_VEPRAD_Ngrams_Zipf.png', dpi=300)
plt.close()

# Fig 2: PPL i WER (Natural vs TTS)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=300)
ppl_labels = ['1-gram\n(Test)', '2-gram\n(Test)', '3-gram\n(Test)', '3-gram\n(Held-out)', 'In-domain\n(Forecast)']
ppl_vals = [472.52, 19.67, 7.04, 9.30, 4.69]
b1 = ax1.bar(ppl_labels, ppl_vals, color=['#94A3B8', '#3B82F6', '#1B365D', '#0D9488', '#16A34A'], width=0.52)
ax1.set_yscale('log')
ax1.set_ylim(1, 1200)
ax1.set_title('(a) VEPRAD Language Model Perplexity (Log Scale)', fontweight='bold')
ax1.set_ylabel('Perplexity (PPL)')
ax1.grid(axis='y', linestyle='--', alpha=0.4)
for b in b1:
    ax1.text(b.get_x() + b.get_width()/2, b.get_height() * 1.15, f"{b.get_height():.2f}", ha='center', fontsize=8.5, fontweight='bold')

cats = ['Male\n(N=437)', 'Female\n(N=65)', 'Total ASR\n(N=502)', 'TTS SpeechT5\n(N=60)']
greedy_w = [40.05, 19.22, 37.38, 64.39]
lm_w = [36.71, 17.53, 34.26, 59.12]
x = np.arange(len(cats))
w = 0.35
r1 = ax2.bar(x - w/2, greedy_w, w, label='Greedy CTC', color='#94A3B8')
r2 = ax2.bar(x + w/2, lm_w, w, label='+ VEPRAD 3g LM', color='#1B365D')
ax2.set_xticks(x)
ax2.set_xticklabels(cats)
ax2.set_ylim(0, 76)
ax2.set_ylabel('Word Error Rate – WER (%)')
ax2.set_title('(b) ASR & Round-Trip TTS Evaluation (WER)', fontweight='bold')
ax2.grid(axis='y', linestyle='--', alpha=0.4)
ax2.legend()
for r in list(r1) + list(r2):
    ax2.text(r.get_x() + r.get_width()/2, r.get_height() + 1.1, f"{r.get_height():.2f}%", ha='center', fontsize=7.5, fontweight='bold')

plt.tight_layout()
plt.savefig('Fig2_VEPRAD_PPL_WER_TTS.png', dpi=300)
plt.close()
print("Generirani Fig1_VEPRAD_Ngrams_Zipf.png i Fig2_VEPRAD_PPL_WER_TTS.png!")
