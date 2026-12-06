"""Eingebrannte Untertitel lesen: Wenn die Untertitel fest im Bild sind, liest die KI sie selbst.

Alle halbe Sekunde wird der untere Bildrand angeschaut. Ist dort heller Text, liest ihn eine
Texterkennung (EasyOCR). Gleicher Text in mehreren Bildern hintereinander = ein Satz mit Anfang und Ende.
"""
import difflib
import re
import subprocess

import numpy as np

from .video import FFMPEG

SCHRITT = 0.5           # Sekunden zwischen zwei Blicken
BREITE, HOEHE = 1280, 240  # Ausschnitt unten in der Mitte, gross genug fuer saubere Leerzeichen


def _leser(sprachen):
    import easyocr
    import torch
    return easyocr.Reader(sprachen, gpu=torch.cuda.is_available(), verbose=False)


def _laenge(video):
    aus = subprocess.run([FFMPEG, "-hide_banner", "-i", str(video)], capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", aus)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0


def lies_eingebrannte(video, sprachen=("en",), fortschritt=True):
    """Gibt eine Liste {text, start, ende} zurueck, wie dialog_zeilen()."""
    leser = _leser(list(sprachen))
    laenge = _laenge(video)
    filt = f"fps={1 / SCHRITT},crop=iw*0.8:ih*0.2:iw*0.1:ih*0.78,scale={BREITE}:{HOEHE}"
    proz = subprocess.Popen([FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(video), "-vf", filt,
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    groesse = BREITE * HOEHE * 3
    funde, vorher_bild, vorher_text, k = [], None, "", 0
    while True:
        roh = proz.stdout.read(groesse)
        if len(roh) < groesse:
            break
        bild = np.frombuffer(roh, np.uint8).reshape(HOEHE, BREITE, 3)
        hell = (bild.min(axis=2) > 215).mean()  # Untertitel sind weisse Schrift
        if hell < 0.003:
            text = ""
        elif vorher_bild is not None and np.abs(bild.astype(np.int16) - vorher_bild).mean() < 3:
            text = vorher_text  # fast gleiches Bild wie eben: gleicher Text, spart Zeit
        else:
            teile = [t for _, t, s in sorted(leser.readtext(bild), key=lambda r: (r[0][0][1] // 20, r[0][0][0]))
                     if s > 0.4]
            text = re.sub(r"\s+", " ", " ".join(teile)).strip()
        funde.append(text)
        vorher_bild, vorher_text = bild.astype(np.int16), text
        k += 1
        if fortschritt and k % 200 == 0 and laenge:
            print(f"\r    lese Untertitel im Bild: {k * SCHRITT / 60:.0f} von {laenge / 60:.0f} Minuten", end="", flush=True)
    proz.wait()
    if fortschritt:
        print()

    # Gleiche Texte hintereinander zu Saetzen zusammenfassen
    zeilen, aktuell = [], None
    for i, text in enumerate(funde):
        gleich = aktuell and text and difflib.SequenceMatcher(None, text, aktuell["text"]).ratio() > 0.8
        if gleich:
            aktuell["ende"] = (i + 1) * SCHRITT
            if len(text) > len(aktuell["text"]):
                aktuell["text"] = text
            continue
        if aktuell:
            zeilen.append(aktuell)
        aktuell = {"text": text, "start": i * SCHRITT, "ende": (i + 1) * SCHRITT} if text else None
    if aktuell:
        zeilen.append(aktuell)
    # Nur echte Saetze: mindestens 3 Buchstaben und mindestens 1 Sekunde zu sehen
    return [z for z in zeilen if len(re.findall(r"[A-Za-zÄÖÜäöüß]", z["text"])) >= 3 and z["ende"] - z["start"] >= 1.0]
