"""Folgen einlesen: pro Untertitel-Satz ein Bild aus der Szene und das Gefuehl laut Lehrer."""
import json
import re
import time
from pathlib import Path

import numpy as np

from . import lehrer, ton
from .video import dialog_zeilen, finde_videos, hole_bilder, lade_untertitel

WURZEL = Path(__file__).resolve().parent.parent
DATEN = WURZEL / "daten"


def folgen_name(video, ordner):
    rel = Path(video).relative_to(ordner).with_suffix("")
    return re.sub(r"[^\w\-]+", "_", str(rel)).strip("_")[:80]


def einlesen(ordner):
    ordner = Path(ordner)
    videos = finde_videos(ordner) if ordner.is_dir() else [ordner]
    if ordner.is_file():
        ordner = ordner.parent
    if not videos:
        print(f"Keine Videos in {ordner} gefunden (.mkv, .mp4, ...).")
        return
    print(f"{len(videos)} Video(s) gefunden.\n")
    for nr, video in enumerate(videos, 1):
        name = folgen_name(video, ordner)
        ziel = DATEN / name
        if (ziel / "zeilen.json").exists():
            if (ziel / "ton.npz").exists():
                print(f"[{nr}/{len(videos)}] {name}: schon eingelesen, uebersprungen")
            else:
                print(f"[{nr}/{len(videos)}] {name}: Bilder schon da, hole noch den Ton")
                ton_einlesen(ziel, video)
            continue
        t0 = time.time()
        try:
            subs, woher = lade_untertitel(video)
        except Exception as e:  # kaputte Datei o. ae.
            print(f"[{nr}/{len(videos)}] {name}: Untertitel nicht lesbar ({e})")
            continue
        if subs is None:
            # Keine Untertitel-Spur: vielleicht sind sie ins Bild eingebrannt. Dann liest die KI sie selbst.
            print(f"[{nr}/{len(videos)}] {name}: keine Untertitel-Spur, suche Untertitel im Bild ...")
            from .eingebrannt import lies_eingebrannte
            zeilen, woher = lies_eingebrannte(video), "eingebrannten Untertiteln (Texterkennung)"
        else:
            zeilen = dialog_zeilen(subs)
        if len(zeilen) < 10:
            print(f"[{nr}/{len(videos)}] {name}: nur {len(zeilen)} Saetze in den Untertiteln, uebersprungen")
            continue
        print(f"[{nr}/{len(videos)}] {name}: {len(zeilen)} Saetze aus {woher}")

        print("    Lehrer liest die Saetze ...", flush=True)
        for z, w in zip(zeilen, lehrer.bewerte([z["text"] for z in zeilen])):
            z["lehrer"] = w

        fertig = [0]

        def weiter():
            fertig[0] += 1
            if fertig[0] % 25 == 0 or fertig[0] == len(zeilen):
                print(f"\r    Bilder holen: {fertig[0]}/{len(zeilen)}", end="", flush=True)

        # Bild aus der Mitte des Satzes: dann sieht man meistens, wer gerade spricht
        mitten = [(z["start"] + z["ende"]) / 2 for z in zeilen]
        for z, bild in zip(zeilen, hole_bilder(video, mitten, ziel / "bilder", weiter)):
            z["bild"] = bild
        print()
        zeilen = [z for z in zeilen if z["bild"]]
        (ziel / "zeilen.json").write_text(json.dumps({"video": video.name, "pfad": str(video), "lehrer_modell": lehrer.MODELL, "zeilen": zeilen}, ensure_ascii=False,
                                                     indent=1), encoding="utf-8")
        ton_einlesen(ziel, video)
        zaehl = {g: 0 for g in lehrer.GEFUEHLE}
        for z in zeilen:
            if max(z["lehrer"]) >= 0.7:
                zaehl[lehrer.GEFUEHLE[z["lehrer"].index(max(z["lehrer"]))]] += 1
        print(f"    fertig in {time.time() - t0:.0f} s. Sichere Gefuehle: "
              + ", ".join(f"{g} {n}" for g, n in zaehl.items()))
    print(f"\nGespeichert in: {DATEN}")


def ton_einlesen(ziel, video):
    """Pro Satz 5 Sekunden Ton um die Satzmitte: Stimme und Musik. Gespeichert werden nur die
    Beschreibungen des Ohrs, nicht der Ton selbst."""
    import json
    zeilen = json.loads((ziel / "zeilen.json").read_text(encoding="utf-8"))["zeilen"]
    print("    Ohr hoert zu ...", flush=True)
    schnipsel = ton.hole_toene(video, [(z["start"] + z["ende"]) / 2 for z in zeilen])
    merk, stimm, musik, sprache = ton.hoere(schnipsel)
    np.savez(ziel / "ton.npz", merkmale=merk, stimmung=stimm, musik=musik, sprache=sprache)
    print(f"    Musik in {(musik > 0.3).mean() * 100:.0f} % der Saetze zu hoeren")
