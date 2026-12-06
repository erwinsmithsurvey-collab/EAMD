"""Video zerlegen: Untertitel finden und Einzelbilder herausholen (mit ffmpeg)."""
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import pysubs2

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
VIDEO_ENDUNGEN = {".mkv", ".mp4", ".avi", ".webm", ".mov", ".m4v"}
UNTERTITEL_ENDUNGEN = [".ass", ".ssa", ".srt", ".vtt"]
# Untertitel-Stile, die kein gesprochener Text sind (Schilder, Lieder, Titel)
KEIN_DIALOG = re.compile(r"sign|song|lyric|kara|title|op\b|ed\b|opening|ending|note|insert", re.I)
BILD_UNTERTITEL = ("hdmv_pgs", "dvd_sub", "dvb_sub", "xsub")
SPRACH_REIHENFOLGE = ["eng", "en", "ger", "deu", "de"]  # der Lehrer versteht Englisch am besten


def finde_videos(ordner):
    return sorted(p for p in Path(ordner).rglob("*") if p.suffix.lower() in VIDEO_ENDUNGEN)


def _untertitel_spuren(video):
    """Liste der Untertitel-Spuren im Video: (nummer, sprache, format, standard)."""
    aus = subprocess.run([FFMPEG, "-hide_banner", "-i", str(video)], capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stderr
    spuren = []
    for m in re.finditer(r"Stream #0:\d+(?:\[\w+\])?(?:\((\w+)\))?: Subtitle: (\w+)(.*)", aus):
        spuren.append((len(spuren), (m.group(1) or "").lower(), m.group(2), "(default)" in m.group(3)))
    return spuren


ENGLISCHE_WOERTER = set("the you i to a and is it what that this of in me my we be not are have do don't i'm "
                        "your for no on just can he she they was all so with will get".split())


def englisch_anteil(subs):
    """Wie viel vom Text sind haeufige englische Woerter? Englisch: meist ueber 25 %. Sprach-Markierungen in
    Videos sind oft falsch (z. B. kroatische Untertitel, die als Englisch markiert sind)."""
    woerter = re.findall(r"[a-z']+", " ".join(z.plaintext for z in subs[:200]).lower())
    return sum(w in ENGLISCHE_WOERTER for w in woerter) / max(len(woerter), 1)


def _hole_spur(video, nummer):
    with tempfile.TemporaryDirectory() as tmp:
        ziel = Path(tmp) / "untertitel.ass"
        subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
                        "-map", f"0:s:{nummer}", str(ziel)], check=True)
        return pysubs2.load(str(ziel), encoding="utf-8")


def lade_untertitel(video):
    """Untertitel neben dem Video (folge.srt, folge.de.ass ...) oder im Video eingebaut.
    Gibt (pysubs2-Datei, Beschreibung) zurueck oder (None, Grund)."""
    video = Path(video)
    daneben = [p for p in video.parent.glob(video.stem + "*")
               if p.suffix.lower() in UNTERTITEL_ENDUNGEN and p != video]
    if daneben:
        daneben.sort(key=lambda p: (not any(f".{s}." in p.name.lower() for s in SPRACH_REIHENFOLGE[:2]), p.name))
        return pysubs2.load(str(daneben[0]), encoding="utf-8"), f"Datei {daneben[0].name}"

    spuren = [s for s in _untertitel_spuren(video) if not s[2].startswith(BILD_UNTERTITEL)]
    if not spuren:
        return None, "keine Text-Untertitel gefunden (Bild-Untertitel kann man nicht lesen)"
    # Englische Spuren zuerst (die Standard-Spur vorne), und pruefen, ob der Text wirklich Englisch ist
    spuren.sort(key=lambda s: (SPRACH_REIHENFOLGE.index(s[1]) if s[1] in SPRACH_REIHENFOLGE[:2] else 9, not s[3]))
    for nummer, sprache, _, _ in spuren[:8]:
        subs = _hole_spur(video, nummer)
        if englisch_anteil(subs) > 0.15:
            return subs, f"eingebaute Spur {nummer} (Englisch geprueft)"
    nummer, sprache = spuren[0][0], spuren[0][1]
    return _hole_spur(video, nummer), f"eingebaute Spur {nummer} ({sprache or '?'}, nicht Englisch!)"


def dialog_zeilen(subs):
    """Nur gesprochene Saetze: ohne Schilder, Liedtexte, Zeichnungen und Doppelte."""
    zeilen, vorher = [], None
    for z in subs:
        if z.is_comment or KEIN_DIALOG.search(z.style or "") or r"\p1" in z.text:
            continue
        text = re.sub(r"\s+", " ", z.plaintext).strip()
        if len(text) < 3 or text == vorher or "♪" in text or "♫" in text:  # ♪ = Liedtext
            continue
        zeilen.append({"text": text, "start": z.start / 1000, "ende": z.end / 1000})
        vorher = text
    return zeilen


def hole_bild(video, sekunde, ziel, breite=320):
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{sekunde:.2f}", "-i", str(video),
                    "-frames:v", "1", "-vf", f"scale={breite}:-2", "-q:v", "3", str(ziel)], check=False)
    return Path(ziel).exists()


def hole_bilder(video, sekunden, ordner, fortschritt=None):
    """Viele Einzelbilder parallel herausholen. Gibt pro Sekunde den Dateinamen oder None zurueck."""
    ordner = Path(ordner)
    ordner.mkdir(parents=True, exist_ok=True)

    def eins(k):
        ziel = ordner / f"{k:04d}.jpg"
        ok = ziel.exists() or hole_bild(video, sekunden[k], ziel)
        if fortschritt:
            fortschritt()
        return ziel.name if ok else None

    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(eins, range(len(sekunden))))
