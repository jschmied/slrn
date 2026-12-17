# SLRN – Spectral Latent Reasoning Network

Forschungsprojekt zu kompakten latenten Gedächtniszuständen: Kann ein fester, kleiner Zustand mit explizitem
Key-Value-Binding unabhängige Beziehungen speichern und wieder auslesen, und hilft dabei eine spektrale Rotation
(komplexe Diagonal-Rekurrenz) gegenüber reellen Zeitbasen?

> **Status:** Planungsphase. Es gibt noch keine Implementierung und keine Messung. Der aktuelle Experimentplan ist
> Version 0.8 (17.12.2026). Alle Zahlen unten sind Vorab-Algebra auf bekannten Basisfunktionen, keine
> Modellergebnisse.

## Fragestellung

1. Reduziert lokale Attention plus ein fester latenter Gedächtniszustand den persistenten Kontextspeicher gegenüber
   globaler Attention bei weitgehend gleicher Retrieval-Qualität (innerhalb der Trainingslänge)?
2. Bringt eine rotierende spektrale Basis einen Vorteil beim **zeitadressierten** Abruf, und welchen Preis hat sie
   beim reinen **Key-adressierten** Abruf ohne bekannten Lag?
3. Wie schneiden die Varianten gegenüber additivem Binding, einem Matrixgedächtnis mit und ohne Zerfall und einem
   etablierten Legendre-/LMU-Zeitgedächtnis bei gleichem Zustandsbudget ab?

## Erster Pilot: Toy-Experimente

Der erste Pilot ist bewusst klein: synthetische Aufgaben, Kontext 512, kleine Modelle, ein exklusives Zeitfenster
auf einer NVIDIA DGX Spark (GB10). Kein Sprachmodell-Training, keine adaptiven latenten Iterationen, kein Routing.

Zwei getrennte Aufgabenarme mit eigenen Modellen, Daten und Checkpoints:

| Arm | Aufgabe | Primärer Test |
|---|---|---|
| **A-K** | Key-adressierter Abruf: Key-Value-Paare, später Abfrage per Key, Lag unbekannt | H1 (Speicher vs. Qualität), H2-K (kein Phasenvorteil erwartet) |
| **A-T** | Zeitadressierter Abruf: mehrere Writes mit demselben Key, Abfrage mit öffentlichem Offset Δ | H2-T (rotierende vs. nichtrotierende Exponentialbasis), Legendre-Vergleich |

### Hypothesen

| ID | Kurzfassung | Vergleich |
|---|---|---|
| H1 | Festes latentes Gedächtnis spart Kontextspeicher bei weitgehend gleicher Qualität | D1 − T0, 16 Paare, Kontext 512 |
| H2-K | Ohne bekannten Lag kein praktischer Phasenvorteil (Erwartung ≤ 0) | D1 − D0, 4 und 16 Paare |
| H2-T-seen / -holdout | Rotierende Exponentialbasis trennt zulässige Zeitkandidaten besser als nichtrotierende, unter derselben Ridge-Dekodierung | D1-L − D0-L, 2/4 Writes, gesehene bzw. ungesehene Offsets, beide Frequenzpermutationen |
| H-T-Leg | Konkurrenzfähigkeit gegenüber einem Legendre-/LMU-Zeitgedächtnis gleicher Größe (keine vorab behauptete Überlegenheit) | D1-L − L16-L |
| H-Bind | Multiplikatives Binding speichert mehr abrufbare Beziehungen als additiver Write | D0 − A0, M0-d vs. D0/D1 |
| H-Decay | Zerfall erklärt einen Teil des Matrixvorteils | M0-d − M0 |

H2-T ist ausdrücklich eng gefasst: ein positiver Befund wäre eine erwartete Replikation bekannter
Basisunterschiede, kein allgemeiner Befund „komplex schlägt reell". Beide Implementierungen sind reell darstellbar.

### Modelle

Alle Gedächtnisvarianten haben **exakt 1024 Byte dynamischen Zustand pro Block** (FP32).

| Kürzel | Beschreibung |
|---|---|
| T0 | Globale Attention (Qualitätsreferenz) |
| T1 | Nur lokale Attention (Fenster ohne Gedächtnis) |
| A0 | Additiver Write, gleiche Faktoren wie D0/D1 |
| D0 | Reelle Diagonal-Rekurrenz (θ = 0), multiplikatives Binding |
| D1 | Komplexe Diagonal-Rekurrenz (16 Modi, feste permutierte Frequenzen) |
| D0-L / D1-L | D0 bzw. D1 mit identischem analytischem Ridge-Lag-Decoder (nur A-T) |
| L16-L | Legendre Delay Network (LMU-Memory), Ordnung 16, Fenster 512, gleicher Ridge-Decoder (nur A-T) |
| M0 / M0-d | 16×16-Matrixgedächtnis ohne bzw. mit gematchtem Zerfall |

A-K screent sieben Varianten, A-T zehn Trainingskonfigurationen (D1-L mit zwei fest vorgegebenen
Frequenzpermutationen P1/P2).

### Methodische Leitplanken

- Hypothesen, Effektmaße, Schwellen (±3 pp praktisch, Äquivalenz [−2, +2] pp) und Multiplizitätskorrektur
  (Bonferroni über die drei H2-Effekte) sind **vor** dem Training festgelegt.
- Gepaarter Cluster-Bootstrap über Sequenzen; drei Bestätigungsseeds; keine Auswahl von Kurvenpunkten,
  Permutationen, Offsets oder Regularisierung nach Testergebnissen.
- Gleiche Trainingsbudgets je Konfiguration (Screening 4M, gemeinsame Eskalation auf 10M Positionen),
  Leckage- und Feature-Paritätskontrollen, Interventionstest für die Offset-Nutzung.
- Filterdiagnostik (Zielgain, Nachbar- und Cross-Candidate-Antworten) wird vor dem Training algebraisch
  vorhergesagt und nach dem Training am Modell gemessen.

## Geplante Struktur

```text
slrn/
  README.md
  pyproject.toml
  configs/          # toy_A.yaml (A-K), toy_AT.yaml (A-T), toy_B.yaml
  slrn/             # model, attention, spectral_state, matrix_state, scan_ref, scan_chunked, train
  data/             # synthetic.py, manifests/
  tests/            # Recurrence, Binding, Write-Formel, Matched Read, Lag-Decoder, Legendre, Leckage, ...
```

Zuerst entstehen sequentieller Referenz-Scan, Datengenerator und die verbindlichen Unit-Tests; Training erst danach.

## Roadmap

1. **G1:** Referenzimplementierung, Datengenerator, Unit-Tests, Prefill/Decode-Parität.
2. **G2a:** Seed-11-Screening beider Arme bei gleichem Budget; Plausibilität (T0 löst, T1 fern auf Zufallsniveau).
3. **G2b:** Bestätigung mit drei Seeds, gepaarte Auswertung der Hypothesen, Kapazitätskurven 1–128.
4. Erst danach: Längenextrapolation (E1), Mode-Gating (H2a), weitere Baselines (HiPPO-LegT, FouT/S4, Griffin,
   Gated DeltaNet), latente Iterationen (H3).

## Lizenz

Noch nicht festgelegt.
