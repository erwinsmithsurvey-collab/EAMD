# EAMD – Emotion And Mimic Detektor

**Eine KI lernt, Gefühle und Mimik in Anime zu erkennen, nur durch Zuschauen. Die Untertitel sind ihr Lehrer.**

Niemand muss der KI sagen, welche Szene traurig oder wütend ist. Das steht schon im Untertitel:

```
Untertitel:  "Why did he have to die?"      → Lehrer (liest nur Text):  traurig
Bild + Ton:  [Szene in dem Moment]          → Schüler lernen: so sieht und klingt traurig aus
```

Danach erkennen drei **Schüler** das Gefühl **ohne Untertitel**:

| Schüler | bekommt |
|---|---|
| Bild-Schüler | das ganze Bild und das Gesicht (Mimik) |
| Ton-Schüler | Stimme und Musik |
| Bild+Ton-Schüler | beides |

Außerdem schätzt EAMD die **Stimmung von Musik** ein, z. B. von Openings.

## Wie es funktioniert

1. **Einlesen:** Für jeden gesprochenen Satz wird ein Bild aus der Mitte des Satzes geholt und 5 Sekunden Ton.
   Untertitel kommen aus der Videodatei, aus einer `.srt`/`.ass`-Datei daneben, oder, wenn sie fest im Bild
   **eingebrannt** sind, liest die KI sie selbst mit Texterkennung (EasyOCR).
   Englische Untertitel werden bevorzugt, und es wird geprüft, ob der Text wirklich Englisch ist
   (Sprach-Markierungen in Videos sind oft falsch).
2. **Lehrer:** Ein Sprachmodell ([emotion-english-distilroberta](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base))
   liest jeden Satz: **wütend, angeekelt, ängstlich, fröhlich, neutral, traurig, überrascht**.
   Gelernt wird nur aus Sätzen, bei denen er sich sicher ist. Sätze ohne Stimme (Liedtexte, Schilder) fliegen raus.
3. **Augen:** [CLIP](https://huggingface.co/openai/clip-vit-base-patch16) kennt 400 Millionen Internetbilder, auch Anime.
   Ein Anime-Gesichtsfinder ([lbpcascade_animeface](https://github.com/nagadomi/lbpcascade_animeface)) schneidet das
   größte Gesicht aus. CLIP beschreibt das ganze Bild und das Gesicht.
4. **Ohr:** [AST](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) macht aus dem Ton ein Spektrogramm
   (ein Bild vom Ton) und beschreibt es. Er kennt auch 7 Musik-Stimmungen.
5. **Fairer Test:** Jede Folge ist einmal die unbekannte Testfolge. Die Schüler lernen mit allen anderen.
6. **Galerie:** eine Seite mit allen Testszenen: Untertitel, Lehrer, Schüler und Musik nebeneinander.

## Installation (Windows)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
Die dritte Zeile ist für NVIDIA-Grafikkarten. ffmpeg ist schon dabei (imageio-ffmpeg).
Beim ersten Start werden die Modelle geladen (zusammen ca. 2 GB).

## Benutzen

```powershell
# Folgen einlesen (Ordner mit .mkv/.mp4, auch Unterordner)
.venv\Scripts\python -m eamd einlesen "C:\Users\DU\Videos\Anime"

# Schüler lernen lassen, fairer Test über alle Folgen
.venv\Scripts\python -m eamd lernen

# Ergebnisse im Browser anschauen
.venv\Scripts\python -m eamd galerie

# Gefühl auf einem Screenshot erkennen
.venv\Scripts\python -m eamd bild screenshot.png

# Stimmung eines Lieds einschätzen (mp3, wav, mkv ...), mit Verlauf alle 10 Sekunden
.venv\Scripts\python -m eamd musik lied.mp3
```

Einlesen dauert pro 24-Minuten-Folge etwa 1 Minute. Mit eingebrannten Untertiteln etwa 5 Minuten pro Stunde Video.

## Erste Ergebnisse

9 Videos (5 Anime, ca. 5 Stunden), 2.766 sichere Sätze, fairer Test (ausgewogen, jedes Gefühl zählt gleich):

| Schüler | Treffer | Raten |
|---|---|---|
| Bild + Gesicht | 18 % | 14 % |
| Stimme + Musik | 19 % | 14 % |
| Bild + Ton | 19 % | 14 % |

**Ehrlich: noch knapp über Raten.** Gefundene Gründe:
- Der Lehrer liest nur Text. Ob jemand „What?!“ wütend oder überrascht sagt, sieht er nicht.
- Das Bild zeigt oft nicht die Person, die spricht.
- Fast die Hälfte der Sätze ist „neutral“, seltene Gefühle wie Angst haben nur ca. 80 Beispiele.

## Experimente

| Frage | So testest du es |
|---|---|
| Hilft mehr Material? | nach 10, 20, 50 Folgen `lernen` und die Prozent vergleichen |
| Was verrät mehr: Bild oder Ton? | Bild-, Ton- und Bild+Ton-Schüler vergleichen |
| Wann irrt sich der Lehrer? | in der Galerie „✗ anders“ anklicken: Wer hat recht? |
| Passt die Musik zur Szene? | Galerie: Ist die Musik traurig, wenn der Satz traurig ist? |

## Nächste Schritte

- Nur Szenen benutzen, in denen ein Gesicht zu sehen ist und gerade gesprochen wird
- Lehrer, der auch die Stimme hört (wie klingt der Satz?)
- Weniger, aber deutlichere Gefühle (positiv / negativ / neutral) als Vergleich
- Live-Modus: Gefühle in einem laufenden Video anzeigen

## Daten und Urheberrecht

EAMD enthält keine Anime-Daten. Jeder benutzt seine eigenen Videos auf seinem eigenen PC.
Eingelesene Bilder, Ergebnisse und Modelle werden nicht hochgeladen (siehe `.gitignore`). Nur privat und nicht kommerziell nutzen.

## Verwandt

- [CAP – Clone Any Playstyle](https://github.com/erwinsmithsurvey-collab/CAP): KI schaut beim Spielen zu und spielt wie du
- [YTTR – YouTube TikTok Reaktor](https://github.com/erwinsmithsurvey-collab/YTTR): KI schaut Videos und reagiert wie Menschen

Alle drei: **KI lernt durch Zuschauen.**

## Lizenz

MIT, siehe [LICENSE](LICENSE).
