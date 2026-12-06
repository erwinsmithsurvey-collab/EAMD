"""Die Schueler lernen, Gefuehle OHNE Untertitel zu erkennen. Der Lehrer (Untertitel) sagt ihnen, was richtig ist.

Drei Schueler:
- Bild-Schueler: sieht das Bild und das Gesicht (Mimik)
- Ton-Schueler: hoert Stimme und Musik
- Bild+Ton-Schueler: beides

Fairer Test: Jede Folge ist einmal die Testfolge. Der Schueler lernt mit allen anderen Folgen und muss
dann eine Folge beurteilen, die er nie gesehen hat. Am Ende wird ueber alle Folgen gemittelt.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from . import lehrer
from .augen import merkmale
from .einlesen import DATEN, WURZEL
from .lehrer import ANZEIGE, GEFUEHLE

MODELL_DATEI = WURZEL / "modelle" / "schueler.pt"
SICHER = 0.6        # nur Saetze, bei denen sich der Lehrer sicher ist
MIN_SPRACHE = 0.2   # ohne Stimme ist es meist ein Liedtext oder ein Schild, kein gesprochener Satz
ARTEN = {"bild": "Bild-Schueler (Bild + Gesicht)", "ton": "Ton-Schueler (Stimme + Musik)",
         "beide": "Bild+Ton-Schueler"}


def lade_folge(ordner):
    """Saetze (mit aktuellem Lehrer), Bild-Merkmale und Ton einer Folge. Rechnet nur, was noch fehlt."""
    datei = ordner / "zeilen.json"
    info = json.loads(datei.read_text(encoding="utf-8"))
    if info.get("lehrer_modell") != lehrer.MODELL:
        print(f"    {ordner.name}: neuer Lehrer liest die Saetze ...")
        for z, w in zip(info["zeilen"], lehrer.bewerte([z["text"] for z in info["zeilen"]])):
            z["lehrer"] = w
        info["lehrer_modell"] = lehrer.MODELL
        datei.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    cache = ordner / "augen.npy"
    if cache.exists():
        f = np.load(cache)
    else:
        print(f"    {ordner.name}: Augen schauen {len(info['zeilen'])} Bilder an ...")
        f = merkmale([Image.open(ordner / "bilder" / z["bild"]) for z in info["zeilen"]])
        np.save(cache, f)
    t = dict(np.load(ordner / "ton.npz")) if (ordner / "ton.npz").exists() else None
    return info["zeilen"], f, t


class Schueler(nn.Module):
    def __init__(self, eingang):
        super().__init__()
        self.netz = nn.Sequential(nn.Dropout(0.3), nn.Linear(eingang, 256), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(256, len(GEFUEHLE)))

    def forward(self, x):
        return self.netz(x)


def trainiere_schueler(xl, yl, runden):
    anzahl = torch.bincount(yl, minlength=len(GEFUEHLE)).float()
    # Seltene Gefuehle staerker gewichten (gedeckelt), sonst sagt er immer das haeufigste
    gewicht = ((anzahl.sum() / anzahl.clamp(min=1)) / len(GEFUEHLE)).clamp(max=10)
    mittel, streu = xl.mean(0), xl.std(0) + 1e-6
    netz = Schueler(xl.shape[1])
    opt = torch.optim.AdamW(netz.parameters(), lr=1e-3, weight_decay=1e-2)
    fn = nn.CrossEntropyLoss(weight=gewicht)
    x = (xl - mittel) / streu
    # Feste Rundenzahl: Der Test wird erst am Ende angeschaut, sonst wuerde man heimlich am Test lernen
    for _ in range(runden):
        netz.train()
        reihen = torch.randperm(len(x))
        for i in range(0, len(x), 64):
            j = reihen[i:i + 64]
            v = fn(netz(x[j]), yl[j])
            opt.zero_grad()
            v.backward()
            opt.step()
    return netz.eval(), mittel, streu


def vorhersage(netz, mittel, streu, x):
    with torch.no_grad():
        return torch.softmax(netz((x - mittel) / streu), 1)


def ausgewogen(vor, echt):
    quoten = [(vor[echt == a] == a).float().mean() for a in range(len(GEFUEHLE)) if (echt == a).any()]
    return float(torch.stack(quoten).mean())


def lernen(runden=40):
    folgen = sorted(p for p in DATEN.glob("*") if (p / "zeilen.json").exists())
    if not folgen:
        print("Noch nichts eingelesen. Zuerst: python -m eamd einlesen \"Ordner mit Folgen\"")
        return
    print(f"{len(folgen)} Folge(n). Bereite vor ...")
    daten, mit_ton = [], True
    for k, ordner in enumerate(folgen):
        zeilen, f, t = lade_folge(ordner)
        mit_ton &= t is not None
        for i, (z, v) in enumerate(zip(zeilen, f)):
            if max(z["lehrer"]) < SICHER:
                continue
            if t is not None and t["sprache"][i] < MIN_SPRACHE:
                continue
            daten.append({"k": k, "folge": ordner.name, "z": z, "bild": v, "y": z["lehrer"].index(max(z["lehrer"])),
                          "ton": None if t is None else t["merkmale"][i],
                          "musik": None if t is None else (float(t["musik"][i]), t["stimmung"][i])})
    if not mit_ton:
        print("Hinweis: Bei manchen Folgen fehlt der Ton. Starte 'einlesen' noch einmal, dann wird er nachgeholt.")
    y_alle = torch.tensor([d["y"] for d in daten])
    print(f"{len(daten)} sichere Saetze: " + ", ".join(
        f"{ANZEIGE[g]} {int(n)}" for g, n in zip(GEFUEHLE, torch.bincount(y_alle, minlength=len(GEFUEHLE)))))
    if len(daten) < 100 or len(folgen) < 2:
        print("Zu wenig Daten: mindestens 2 Folgen und 100 sichere Saetze.")
        return

    def x(liste, art):
        if art == "beide":
            return torch.tensor(np.stack([np.concatenate([d["bild"], d["ton"]]) for d in liste]))
        return torch.tensor(np.stack([d[art] for d in liste]))

    arten = ["bild", "ton", "beide"] if mit_ton else ["bild"]
    print(f"\nFairer Test: {len(folgen)} Runden, jede Folge ist einmal die unbekannte Testfolge.\n")
    kopf = f"  {'Testfolge':<42}{'Saetze':>7}" + "".join(f"{a:>8}" for a in arten) + f"{'Raten':>8}"
    print(kopf + "\n  " + "-" * (len(kopf) - 2))
    ergebnisse = {a: [] for a in arten}
    galerie, gewichte = [], []
    for k, ordner in enumerate(folgen):
        lern = [d for d in daten if d["k"] != k]
        test = [d for d in daten if d["k"] == k]
        if len(test) < 10:
            continue
        yl = torch.tensor([d["y"] for d in lern])
        yt = torch.tensor([d["y"] for d in test])
        zeile = f"  {ordner.name[:41]:<42}{len(test):>7}"
        vorhersagen = {}
        for art in arten:
            p = vorhersage(*trainiere_schueler(x(lern, art), yl, runden), x(test, art))
            q = ausgewogen(p.argmax(1), yt)
            ergebnisse[art].append(q)
            vorhersagen[art] = p
            zeile += f"{q * 100:7.0f}%"
        gewichte.append(len(test))
        print(zeile + f"{100 / len(set(yt.tolist())):7.0f}%", flush=True)
        for n, d in enumerate(test):
            e = {"folge": d["folge"], "datei": d["z"]["bild"], "text": d["z"]["text"], "lehrer": d["y"]}
            for art, p in vorhersagen.items():
                e[art] = [round(float(v), 3) for v in p[n]]
            if d["musik"] is not None:
                e["musik"] = round(d["musik"][0], 3)
                e["stimmung"] = [round(float(v), 3) for v in d["musik"][1]]
            galerie.append(e)

    print("\n  Durchschnitt (ausgewogen: jedes Gefuehl zaehlt gleich, Raten waere "
          f"{100 / len(GEFUEHLE):.0f} %):")
    for art in arten:
        print(f"    {ARTEN[art]:<34} {np.average(ergebnisse[art], weights=gewichte) * 100:4.0f} %")

    # Zum Schluss mit ALLEN Folgen lernen: das ist der Schueler fuer 'bild' und neue Folgen
    y = torch.tensor([d["y"] for d in daten])
    gespeichert = {"gefuehle": GEFUEHLE}
    for art in arten:
        netz, mittel, streu = trainiere_schueler(x(daten, art), y, runden)
        gespeichert[art] = {"gewichte": netz.state_dict(), "mittel": mittel, "streu": streu,
                            "eingang": int(mittel.shape[0])}
    MODELL_DATEI.parent.mkdir(parents=True, exist_ok=True)
    torch.save(gespeichert, MODELL_DATEI)
    (WURZEL / "modelle" / "galerie.json").write_text(json.dumps(galerie, ensure_ascii=False), encoding="utf-8")
    print("\nGespeichert. Anschauen: python -m eamd galerie")


def lade_schueler(art="bild"):
    if not MODELL_DATEI.exists():
        return None
    s = torch.load(MODELL_DATEI, weights_only=False)
    if art not in s or s.get("gefuehle") != GEFUEHLE:
        return None
    netz = Schueler(s[art]["eingang"])
    netz.load_state_dict(s[art]["gewichte"])
    return netz.eval(), s[art]["mittel"], s[art]["streu"]


def bild_erkennen(pfad):
    geladen = lade_schueler("bild")
    if geladen is None:
        print("Noch kein Schueler. Zuerst: python -m eamd lernen")
        return
    bild = Image.open(pfad)
    from .augen import finde_gesicht
    p = vorhersage(*geladen, torch.tensor(merkmale([bild])))[0]
    print(f"{Path(pfad).name}:  " + ("Gesicht gefunden" if finde_gesicht(bild.convert('RGB')) else "kein Gesicht gefunden"))
    for k in p.argsort(descending=True):
        print(f"  {ANZEIGE[GEFUEHLE[k]]:>11}: {p[k] * 100:3.0f} %  " + "#" * int(p[k] * 30))
