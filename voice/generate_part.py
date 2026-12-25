#!/usr/bin/env python3
"""Generate one part of the voiceover on a GitHub runner.

Consistency rules (same as the approved local sample):
- same reference voice, conditionals prepared once per part
- same settings everywhere, seed fixed per paragraph index
- paragraphs generated sequentially inside the part, joined with 0.45s pauses
Usage: generate_part.py <part_index> <total_parts>
Reads voice/script.txt and voice/reference-voice-clean.wav from repo root.
Writes part-<index>.wav
"""
import os, sys, time
os.environ.setdefault('TQDM_DISABLE', '1')
from pathlib import Path
import scipy.io.wavfile as wavfile
import torch
from chatterbox.tts_turbo import ChatterboxTurboTTS

part, total = int(sys.argv[1]), int(sys.argv[2])
paras = [p.strip() for p in Path('voice/script.txt').read_text().split('\n\n') if p.strip()]
# contiguous slice, balanced by word count so all runners finish together
target = sum(len(p.split()) for p in paras) / total
bounds, acc = [0], 0
for i, p in enumerate(paras):
    acc += len(p.split())
    if len(bounds) < total and acc >= target * len(bounds):
        bounds.append(i + 1)
bounds.append(len(paras))
mine = list(enumerate(paras))[bounds[part]:bounds[part + 1]]
print('part', part, 'paras', [i for i, _ in mine], flush=True)
if not mine:
    wavfile.write(f'part-{part:02d}.wav', 24000, torch.zeros(1).numpy())
    sys.exit(0)

t0 = time.time()
model = ChatterboxTurboTTS.from_pretrained(device='cpu')
print('model loaded', round(time.time() - t0, 1), 's', flush=True)
model.prepare_conditionals('voice/reference-voice-clean.wav')

chunks = []
for i, p in mine:
    t = time.time()
    torch.manual_seed(1234 + i)
    wav = model.generate(p)
    chunks.append(wav)
    print(i, len(p.split()), 'words', round(wav.shape[-1] / model.sr, 2),
          's audio', round(time.time() - t, 1), 's gen', flush=True)

sil = torch.zeros(1, int(0.45 * model.sr))
parts = []
for j, c in enumerate(chunks):
    parts.append(c)
    if j < len(chunks) - 1:
        parts.append(sil)
y = torch.cat(parts, dim=1)
# Write 16-bit PCM (not float): Python's wave module in the join job
# cannot read IEEE-float WAV (wave.Error: unknown format: 3).
pcm = (y.squeeze(0).clamp(-1, 1).numpy() * 32767).astype('int16')
wavfile.write(f'part-{part:02d}.wav', model.sr, pcm)
print('WROTE', f'part-{part:02d}.wav', round(y.shape[-1] / model.sr, 2), 's')
