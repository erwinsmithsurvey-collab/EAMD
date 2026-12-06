"""Die Augen: beschreiben ein Bild mit Zahlen, damit die Schueler daraus lernen koennen.

- CLIP hat 400 Millionen Bilder aus dem Internet mit ihren Beschreibungen gesehen, auch Zeichnungen und Anime.
  Er beschreibt das ganze Bild (Stimmung, Farben, was passiert).
- Ein Anime-Gesichtsfinder sucht das groesste Gesicht. Dieses Gesicht wird extra von CLIP beschrieben:
  Das ist die Mimik.
Zusammen: 512 Zahlen fuers ganze Bild + 512 fuers Gesicht + 1 (Gesicht gefunden ja/nein).
"""
import urllib.request

import numpy as np
from PIL import Image

from .einlesen import WURZEL

CLIP = "openai/clip-vit-base-patch16"
GESICHT_DATEI = WURZEL / "modelle" / "lbpcascade_animeface.xml"
GESICHT_URL = "https://raw.githubusercontent.com/nagadomi/lbpcascade_animeface/master/lbpcascade_animeface.xml"
GROESSE = 512 * 2 + 1

_clip = None
_finder = None


def _lade_clip():
    global _clip
    if _clip is None:
        import torch
        from transformers import CLIPImageProcessor, CLIPModel
        from transformers.utils import logging
        logging.set_verbosity_error()
        geraet = "cuda" if torch.cuda.is_available() else "cpu"
        _clip = (CLIPModel.from_pretrained(CLIP).eval().to(geraet), CLIPImageProcessor.from_pretrained(CLIP), geraet)
    return _clip


def _lade_finder():
    global _finder
    if _finder is None:
        import cv2
        if not GESICHT_DATEI.exists():
            GESICHT_DATEI.parent.mkdir(parents=True, exist_ok=True)
            print("    lade Anime-Gesichtsfinder ...")
            urllib.request.urlretrieve(GESICHT_URL, GESICHT_DATEI)
        _finder = cv2.CascadeClassifier(str(GESICHT_DATEI))
    return _finder


def finde_gesicht(bild):
    """Groesstes Anime-Gesicht als (links, oben, rechts, unten) mit etwas Rand, oder None."""
    import cv2
    grau = cv2.equalizeHist(cv2.cvtColor(np.asarray(bild.convert("RGB")), cv2.COLOR_RGB2GRAY))
    min_seite = max(24, bild.height // 10)
    gesichter = _lade_finder().detectMultiScale(grau, scaleFactor=1.1, minNeighbors=4, minSize=(min_seite, min_seite))
    if len(gesichter) == 0:
        return None
    x, y, w, h = max(gesichter, key=lambda g: g[2] * g[3])
    rand = int(0.25 * w)
    return (max(0, x - rand), max(0, y - rand), min(bild.width, x + w + rand), min(bild.height, y + h + rand))


def _clip_merkmale(bilder):
    import torch
    m, vorbereiten, geraet = _lade_clip()
    aus = []
    for i in range(0, len(bilder), 64):
        x = vorbereiten(images=bilder[i:i + 64], return_tensors="pt")["pixel_values"].to(geraet)
        with torch.no_grad():
            f = m.get_image_features(pixel_values=x)
            if not torch.is_tensor(f):  # neuere transformers geben ein Objekt zurueck
                f = f.pooler_output if getattr(f, "pooler_output", None) is not None else f[0]
        aus.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
    return np.concatenate(aus) if aus else np.zeros((0, 512), np.float32)


def merkmale(bilder):
    """Liste von PIL-Bildern -> Matrix (Anzahl x 1025)."""
    bilder = [b.convert("RGB") for b in bilder]
    ganz = _clip_merkmale(bilder)
    boxen = [finde_gesicht(b) for b in bilder]
    mit = [k for k, b in enumerate(boxen) if b is not None]
    gesicht = np.zeros_like(ganz)
    if mit:
        gesicht[mit] = _clip_merkmale([bilder[k].crop(boxen[k]) for k in mit])
    hat = np.array([[b is not None] for b in boxen], np.float32)
    return np.concatenate([ganz, gesicht, hat], axis=1).astype(np.float32)


def lade_bilder(pfade):
    return [Image.open(p) for p in pfade]
