"""Der Lehrer: liest einen Untertitel-Satz und sagt, welches Gefuehl darin steckt.

Er sieht das Bild nicht, nur den Text. Spaeter sollen die Schueler das Gefuehl ohne Text erkennen.
Er kennt 7 Gefuehle, auch "neutral" und "ueberrascht": Ein ganz normaler Satz wie "Gehen wir rein?"
muss so nicht in ein Gefuehl gezwungen werden. Er versteht Englisch am besten,
darum werden englische Untertitel bevorzugt.
"""
GEFUEHLE = ["wuetend", "angeekelt", "aengstlich", "froehlich", "neutral", "traurig", "ueberrascht"]
ANZEIGE = {"wuetend": "wütend", "angeekelt": "angeekelt", "aengstlich": "ängstlich", "froehlich": "fröhlich",
           "neutral": "neutral", "traurig": "traurig", "ueberrascht": "überrascht"}
_NAMEN = {"anger": "wuetend", "disgust": "angeekelt", "fear": "aengstlich", "joy": "froehlich",
          "neutral": "neutral", "sadness": "traurig", "surprise": "ueberrascht"}
MODELL = "j-hartmann/emotion-english-distilroberta-base"

_pipe = None


def _lade():
    global _pipe
    if _pipe is None:
        import torch
        from transformers import pipeline
        from transformers.utils import logging
        logging.set_verbosity_error()
        _pipe = pipeline("text-classification", model=MODELL, top_k=None,
                         device=0 if torch.cuda.is_available() else -1)
    return _pipe


def bewerte(saetze, stapel=64):
    """Fuer jeden Satz: Liste von Wahrscheinlichkeiten in der Reihenfolge von GEFUEHLE."""
    pipe = _lade()
    aus = []
    for i in range(0, len(saetze), stapel):
        for ergebnis in pipe(saetze[i:i + stapel], truncation=True):
            w = {_NAMEN[e["label"]]: e["score"] for e in ergebnis}
            aus.append([round(float(w[g]), 4) for g in GEFUEHLE])
    return aus
