"""Das Ohr: hoert Ton und Musik und beschreibt sie.

Benutzt AST (Audio Spectrogram Transformer). Er hat Millionen YouTube-Tonschnipsel gehoert (AudioSet)
und macht aus Ton zuerst ein Spektrogramm, also ein Bild vom Ton, und schaut es sich dann an.
Er liefert zwei Dinge:
- 768 Zahlen, die den Klang beschreiben (damit lernt der Ton-Schueler die Gefuehle aus den Untertiteln)
- direkt eine Musik-Stimmung: froehlich, lustig, traurig, zaertlich, spannend, wuetend, gruselig
"""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .video import FFMPEG

MODELL = "MIT/ast-finetuned-audioset-10-10-0.4593"
RATE = 16000
STIMMUNGEN = {"Happy music": "froehlich", "Funny music": "lustig", "Sad music": "traurig",
              "Tender music": "zaertlich", "Exciting music": "spannend", "Angry music": "wuetend",
              "Scary music": "gruselig"}
ANZEIGE = {"froehlich": "fröhlich", "lustig": "lustig", "traurig": "traurig", "zaertlich": "zärtlich",
           "spannend": "spannend", "wuetend": "wütend", "gruselig": "gruselig"}

_ohr = None


def ohr():
    global _ohr
    if _ohr is None:
        import torch
        from transformers import ASTForAudioClassification, AutoFeatureExtractor
        import warnings
        from transformers.utils import logging
        logging.set_verbosity_error()
        warnings.filterwarnings("ignore", category=UserWarning)
        geraet = "cuda" if torch.cuda.is_available() else "cpu"
        m = ASTForAudioClassification.from_pretrained(MODELL).eval().to(geraet)
        namen = m.config.id2label
        idx = {namen[i]: i for i in namen}
        _ohr = (m, AutoFeatureExtractor.from_pretrained(MODELL), geraet,
                [idx[n] for n in STIMMUNGEN], idx["Music"], idx["Speech"])
    return _ohr


def hole_ton(datei, start=None, dauer=None):
    """Ton als Zahlenreihe (16000 pro Sekunde, mono). Ohne start/dauer: die ganze Datei."""
    befehl = [FFMPEG, "-hide_banner", "-loglevel", "error"]
    if start is not None:
        befehl += ["-ss", f"{max(start, 0):.2f}"]
    befehl += ["-i", str(datei)]
    if dauer is not None:
        befehl += ["-t", f"{dauer:.2f}"]
    befehl += ["-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    roh = subprocess.run(befehl, capture_output=True).stdout
    return np.frombuffer(roh, np.int16).astype(np.float32) / 32768


def hole_toene(video, mitten, dauer=5.0):
    """Pro Satz ein Tonschnipsel um die Satzmitte herum (Stimme und Hintergrundmusik zusammen)."""
    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(lambda t: hole_ton(video, t - dauer / 2, dauer), mitten))


def hoere(schnipsel, stapel=16):
    """Liste von Tonschnipseln -> (Merkmale N x 768, Stimmungen N x 7, Musik N, Sprache N)."""
    import torch
    m, vorbereiten, geraet, stimm_idx, musik_idx, sprach_idx = ohr()
    merk, stimm, musik, sprache = [], [], [], []
    for i in range(0, len(schnipsel), stapel):
        teil = [s if len(s) >= RATE // 2 else np.zeros(RATE, np.float32) for s in schnipsel[i:i + stapel]]
        x = vorbereiten(teil, sampling_rate=RATE, return_tensors="pt")["input_values"].to(geraet)
        with torch.no_grad():
            h = m.audio_spectrogram_transformer(x).pooler_output
            p = torch.sigmoid(m.classifier(h))
        merk.append(h.float().cpu().numpy())
        stimm.append(p[:, stimm_idx].float().cpu().numpy())
        musik.append(p[:, musik_idx].float().cpu().numpy())
        sprache.append(p[:, sprach_idx].float().cpu().numpy())
    return np.concatenate(merk), np.concatenate(stimm), np.concatenate(musik), np.concatenate(sprache)


def musik_stimmung(datei, fenster=10):
    """Eine Musik- oder Videodatei anhoeren und ihre Stimmung einschaetzen, Abschnitt fuer Abschnitt."""
    ton = hole_ton(datei)
    if len(ton) < RATE:
        print("Kein Ton gefunden.")
        return
    n = fenster * RATE
    stuecke = [ton[i:i + n] for i in range(0, len(ton), n) if len(ton[i:i + n]) >= RATE * 2]
    _, stimm, musik, _ = hoere(stuecke)
    namen = list(STIMMUNGEN.values())
    # Anteile statt Rohwerte: welche Stimmung ueberwiegt
    anteil = stimm / np.maximum(stimm.sum(1, keepdims=True), 1e-6)
    gesamt = (anteil * musik[:, None]).sum(0) / max(musik.sum(), 1e-6)
    print(f"\n{Path(datei).name}  ({len(ton) / RATE / 60:.1f} Minuten, Musik zu hoeren: {musik.mean() * 100:.0f} %)\n")
    print("Stimmung insgesamt:")
    for k in gesamt.argsort()[::-1]:
        print(f"  {ANZEIGE[namen[k]]:>10}: {gesamt[k] * 100:3.0f} %  " + "#" * int(gesamt[k] * 40))
    print(f"\nVerlauf (alle {fenster} Sekunden):")
    for i, (a, mu) in enumerate(zip(anteil, musik)):
        zeit = f"{i * fenster // 60:2d}:{i * fenster % 60:02d}"
        if mu < 0.2:
            print(f"  {zeit}  (kaum Musik)")
        else:
            k = a.argmax()
            print(f"  {zeit}  {ANZEIGE[namen[k]]:<10} {a[k] * 100:3.0f} %")
