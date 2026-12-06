"""Eine Seite zum Anschauen: Testbilder mit Untertitel, was der Lehrer sagt und was der Schueler raet."""
import html
import json
import os
import webbrowser

from .einlesen import DATEN, WURZEL
from .lehrer import ANZEIGE, GEFUEHLE
from .ton import ANZEIGE as MUSIK_ANZEIGE, STIMMUNGEN

FARBE = {"wuetend": "#e5484d", "angeekelt": "#46a758", "aengstlich": "#8e4ec6", "froehlich": "#f5a524",
         "neutral": "#8b8d98", "traurig": "#3e63dd", "ueberrascht": "#12a594"}


def galerie(oeffnen=True):
    quelle = WURZEL / "modelle" / "galerie.json"
    if not quelle.exists():
        print("Noch keine Ergebnisse. Zuerst: python -m eamd lernen")
        return
    eintraege = json.loads(quelle.read_text(encoding="utf-8"))
    ziel = WURZEL / "galerie.html"
    arten = [a for a in ("beide", "bild", "ton") if a in eintraege[0]]
    haupt = arten[0]  # der beste verfuegbare Schueler wird gross gezeigt
    NAME = {"bild": "nur Bild", "ton": "nur Ton", "beide": "Bild+Ton"}
    quoten = {a: sum(e[a].index(max(e[a])) == e["lehrer"] for e in eintraege) / len(eintraege) for a in arten}
    richtig = round(quoten[haupt] * len(eintraege))
    karten = []
    for e in eintraege:
        ki = e[haupt].index(max(e[haupt]))
        g_l, g_k = GEFUEHLE[e["lehrer"]], GEFUEHLE[ki]
        balken = "".join(
            f'<div class="b"><span>{ANZEIGE[g]}</span><i style="width:{p * 100:.0f}%;background:{FARBE[g]}"></i>'
            f'<em>{p * 100:.0f}%</em></div>' for g, p in zip(GEFUEHLE, e[haupt]))
        andere = " · ".join(f'{NAME[a]}: {ANZEIGE[GEFUEHLE[e[a].index(max(e[a]))]]}' for a in arten if a != haupt)
        musik = ""
        if e.get("musik", 0) > 0.3:
            s = e["stimmung"]
            musik = f'<p class="m">🎵 Musik klingt: {MUSIK_ANZEIGE[list(STIMMUNGEN.values())[s.index(max(s))]]}</p>'
        elif "musik" in e:
            musik = '<p class="m">🎵 kaum Musik</p>'
        bild = os.path.relpath(DATEN / e["folge"] / "bilder" / e["datei"], WURZEL).replace("\\", "/")
        karten.append(
            f'<div class="k {"ok" if ki == e["lehrer"] else "nein"}" data-ok="{int(ki == e["lehrer"])}">'
            f'<img src="{html.escape(bild)}" loading="lazy">'
            f'<p class="t">„{html.escape(e["text"])}“</p>'
            f'<p>Lehrer (Text): <b style="color:{FARBE[g_l]}">{ANZEIGE[g_l]}</b> · '
            f'Schüler ({NAME[haupt]}): <b style="color:{FARBE[g_k]}">{ANZEIGE[g_k]}</b> {"✓" if ki == e["lehrer"] else "✗"}</p>'
            f'{balken}<p class="m">{andere}</p>{musik}</div>')
    seite = f"""<!DOCTYPE html><html lang="de"><head><meta charset="utf-8"><title>EAMD – Emotion And Mimic Detektor: Galerie</title>
<style>
body{{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:0;padding:20px}}
h1{{margin:0 0 4px}} .sub{{color:#aaa;margin:0 0 16px}}
.f button{{background:#222;color:#eee;border:1px solid #444;border-radius:6px;padding:6px 12px;margin-right:6px;cursor:pointer}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px;margin-top:14px}}
.k{{background:#1b1b1b;border-radius:10px;padding:10px;border:2px solid #333}} .k.ok{{border-color:#2f6f3e}}
.k img{{width:100%;border-radius:6px;display:block}} .k p{{margin:6px 0;font-size:14px}} .t{{font-style:italic;color:#ccc}} .m{{color:#999;font-size:13px}}
.b{{display:grid;grid-template-columns:80px 1fr 40px;align-items:center;gap:6px;font-size:12px;color:#aaa}}
.b i{{display:block;height:8px;border-radius:4px}} .b em{{font-style:normal;text-align:right}}
</style></head><body>
<h1>EAMD – Emotion And Mimic Detektor</h1>
<p class="sub">{len(eintraege)} Szenen aus Folgen, die die Schüler nie gesehen haben. Übereinstimmung mit dem Lehrer:
{" · ".join(f"{NAME[a]} {q * 100:.0f} %" for a, q in quoten.items())} (Raten wäre {100 / len(GEFUEHLE):.0f} %).
Der Lehrer liest nur den Untertitel. Manchmal hat auch der Lehrer unrecht.</p>
<div class="f"><button onclick="z('')">alle</button><button onclick="z('1')">✓ gleich</button><button onclick="z('0')">✗ anders</button></div>
<div class="g">{''.join(karten)}</div>
<script>function z(w){{document.querySelectorAll('.k').forEach(k=>k.style.display=(!w||k.dataset.ok===w)?'':'none')}}</script>
</body></html>"""
    ziel.write_text(seite, encoding="utf-8")
    print(f"Galerie: {ziel}")
    if oeffnen:
        oeffne_im_browser(ziel)


def oeffne_im_browser(datei):
    """Im Webbrowser oeffnen, nicht im Programm, das zufaellig fuer .html eingestellt ist (z. B. VS Code)."""
    import subprocess
    import sys
    if sys.platform == "win32":
        import winreg
        for wurzel in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            try:
                with winreg.OpenKey(wurzel, r"SOFTWARE\Clients\StartMenuInternet") as k:
                    for i in range(winreg.QueryInfoKey(k)[0]):
                        name = winreg.EnumKey(k, i)
                        if name.upper().startswith("IEXPLORE"):
                            continue
                        befehl = winreg.QueryValue(k, name + r"\shell\open\command").strip('"').split('"')[0]
                        if os.path.exists(befehl):
                            subprocess.Popen([befehl, datei.as_uri()])
                            return
            except OSError:
                continue
    webbrowser.open(datei.as_uri())
