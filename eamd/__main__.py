"""EAMD - Emotion And Mimic Detektor: python -m eamd <befehl>"""
import argparse
import sys


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="python -m eamd",
                                description="EAMD: KI lernt Gefuehle und Mimik in Anime zu erkennen. Die Untertitel sind der Lehrer.")
    sub = p.add_subparsers(dest="befehl", required=True)
    s = sub.add_parser("einlesen", help="Folgen einlesen (Ordner oder einzelne Datei)")
    s.add_argument("ordner")
    s = sub.add_parser("lernen", help="Schueler trainieren und testen")
    s.add_argument("--runden", type=int, default=60)
    sub.add_parser("galerie", help="Ergebnisse als Seite im Browser anschauen")
    s = sub.add_parser("bild", help="Gefuehl auf einem Screenshot erkennen")
    s.add_argument("pfad")
    s = sub.add_parser("musik", help="Stimmung einer Musik- oder Videodatei einschaetzen")
    s.add_argument("pfad")
    a = p.parse_args()

    if a.befehl == "einlesen":
        from .einlesen import einlesen
        einlesen(a.ordner)
    elif a.befehl == "lernen":
        from .lernen import lernen
        lernen(a.runden)
    elif a.befehl == "galerie":
        from .galerie import galerie
        galerie()
    elif a.befehl == "bild":
        from .lernen import bild_erkennen
        bild_erkennen(a.pfad)
    elif a.befehl == "musik":
        from .ton import musik_stimmung
        musik_stimmung(a.pfad)


if __name__ == "__main__":
    main()
