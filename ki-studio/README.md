# KI-Kreativstudio

Ein Arbeitsplatz für 16 kostenlose KI-Kreativtools, mit einer Werkstatt, die komplett im Browser läuft.

## Was diese Fassung kann

Alle KI-Werkzeuge laufen mit freien Open-Source-Modellen direkt im Browser. Du brauchst dafür kein Konto, und es entstehen keine Kosten. Jedes Modell lädt beim ersten Benutzen einmal von Hugging Face und bleibt danach im Browser gespeichert.

| Werkzeug | Modell | Lizenz |
|---|---|---|
| KI-Chat, Texte, Prompts verbessern | Qwen 2.5 Instruct (0,5 oder 1,5 Mrd. Parameter) | Apache 2.0 |
| Bild zu Prompt | SmolVLM 256M und Qwen 2.5 | Apache 2.0 |
| Diktat und Audio abtippen | Whisper Tiny oder Base | MIT |
| Hintergrund entfernen | MODNet | Apache 2.0 |
| KI-Vergrößern 2× | Swin2SR | Apache 2.0 |
| Foto zu 3D-Relief | Depth Anything Small | Apache 2.0 |
| Vorlesen | Stimmen des Betriebssystems | – |

Texte, Bilder und Aufnahmen verlassen den Rechner nicht.

## Zwei Fassungen, eine Datei

`index.html` erkennt, wo sie läuft:

- **Als Claude-Artefakt:** Chat, Vorlesen und Diktat nutzen Claude. Die Open-Source-Modelle richtest du einmal von Hand ein.
- **Überall sonst** (z. B. GitHub Pages): Freie Modelle ersetzen Claude, und alles lädt sich selbst.

## Technik

- `index.html`: die ganze Oberfläche, ohne Build-Schritt
- `ai-worker.js`: rechnet die Modelle im Hintergrund (transformers.js 4.3.2 und ONNX Runtime Web)
- `vendor/`: mitgelieferte ONNX Runtime. transformers.js kommt hier von jsDelivr, im Artefakt aus einer mitgelieferten Kopie
- `models/`: Konfigurationsdateien für die Artefakt-Fassung

Mit Grafikbeschleunigung (WebGPU, z. B. in aktuellem Chrome oder Edge) laufen Chat und Bildanalyse deutlich schneller. Ohne sie rechnet alles auf dem Prozessor.
