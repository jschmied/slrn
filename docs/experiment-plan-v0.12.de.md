# Spectral Latent Reasoning Network (SLRN)

**Forschungs- und Experimentplan | Version 0.12 | 18. Dezember 2026**

**Zielplattform:** NVIDIA DGX Spark (GB10, 128 GB Unified Memory)  
**Geltungsbereich.** Der Toy-Pilot für Gedächtnis und spektrale Rekurrenz bleibt auf dem Stand von v0.11 vom 17. Dezember 2026. Die Korrekturen aus dem G1-Review gelten unverändert. Den Verlauf der Experimente dokumentiert die [Projekthistorie](history.md).

**Zwei Vorschläge in Abschnitt 9.** G2-Clifford und SIR bei G3 sind mögliche Zusätze. Beide sind nicht freigegeben und erfordern jeweils einen neuen Entscheid nach G2. Es kommt kein Training oder Budget hinzu. Die 17 Konfigurationen, Daten, Manifeste, Haupttests H1/H2, Schwellen, Statistik, Positionsbudgets und 1024 B Zustand pro Block bleiben unverändert.

---

## 1. Forschungsfrage und Entscheidung

Kann ein komprimierter latenter Zustand mit zusammenpassendem Binding und Retrieval bei gleichem Speicherbudget unabhängige Beziehungen speichern und rekonstruieren? Hilft eine spektrale Rotation bei zeitadressiertem Retrieval, und welchen Preis hat sie bei reiner Key-Adressierung ohne bekannten Lag? Wie schneiden die Varianten gegenüber additivem Binding und einem Matrixgedächtnis mit und ohne gematchtem Zerfall ab?

**Die primären Hypothesen des ersten Piloten sind H1, H2-K und H2-T; H-Bind und H-Decay sind verbindliche Kontrollvergleiche, E1 ist separat.** H2-K und H2-T sind zwei getrennte, vorab definierte Tests mit separaten Trainingsdaten und Checkpoints; H2-T vergleicht ausschließlich rotierende gegen nichtrotierende **diagonale Exponentialbasen unter derselben Ridge-Dekodierung** (D1-L vs. D0-L). Kein allgemeiner Test komplexer vs. reeller Gedächtnisse: beide Implementierungen sind reell darstellbar; insbesondere können reelle gekoppelte SSMs oszillatorische Eigenmodi besitzen. Ein zusätzlicher verpflichtender Vergleich mit L16-L (Legendre/LMU) prüft die praktische Konkurrenzfähigkeit. Beide Frequenzpermutationen sind feste Faktoren; keine nach Testleistung gewählte Permutation. H2-T-seen und H2-T-holdout sind getrennte vorab fixierte Effekte; T0 mit Offset-Feature ist praktische Qualitätsreferenz. Ein Sieg nur gegen D0 ohne analytischen Lag-Read ist kein bestandener Haupttest. Die Kapazitätskurve, die gleich großen Matrix-State-Kontrollen M0 und M0-d, der additive Write-Kontrollzustand A0 und ein eigenständiges Extrapolationsprotokoll gehören zum Pilot. Ein großes Sprachmodell, adaptive latente Iterationen, Kommunikationsrouting und Primzahlfrequenzen sind ausdrücklich nicht Teil des Implementierungs- oder Trainingsauftrags.

### 1.1 Hypothesen

| ID | Hypothese | Direktvergleich |
|---|---|---|
| H1 | Lokale Attention plus ein fester latenter Gedächtniszustand reduziert den persistenten Kontextspeicher gegenüber globaler Attention bei weitgehend gleicher Retrieval-Qualität **innerhalb der Trainingslänge**. | D1−T0 bei 16 Paaren, Kontext 512; D0/M0−T0 und Vergleich mit T1 sekundär |
| H2-K | Ohne bekannten Lag ist bei reiner Key-Abfrage kein praktischer Phasenvorteil zu erwarten; die Vorhersage ist D1−D0 ≤0 bzw. praktisch null. | A-K, D1−D0 bei 4 und 16 Paaren, gleich gewichtet |
| H2-T-seen | Eine rotierende diagonale Exponentialbasis kann mit gleicher Ridge-Dekodierung die zulässigen Zielkandidaten besser trennen als eine nichtrotierende Exponentialbasis. Aufgrund der Algebra erwartet, empirisch falsifizierbar. | AT2-seen, 2/4 Writes, 128/160/192/224, beide Permutationen gleich gewichtet |
| H2-T-holdout | Der spezifische Exponentialbasis-Vorteil bleibt bei ungesehenen Abfrage-Offsets bestehen. Beide Ridge-Decoder können alle Lags berechnen. | AT2-holdout, 2/4 Writes, 144/176/208, beide Permutationen gleich gewichtet, eingefrorene 512er Checkpoints |
| H-T-Leg (verbindlicher sekundärer Vergleich) | Konkurrenzfähigkeit gegenüber einem etablierten, gut konditionierten reellen, gekoppelten Legendre-Zeitgedächtnis bei gleichem State-Budget. Abstandsabhängige Prior: L16-L trennt bei 32 Schritten besser als P1/P2; bei 4/8/16 beide rotierenden Basen besser, bei 24 nur P1. Keine pauschale Überlegenheit. | D1-L-P1/P2−L16-L für N=2/4, Seen und Hold-out separat; AT-Spacing 8/16/32 und N≥4 nach zufälligem Nachbarabstand; D0-L−L16-L und Kapazitätskurven |
| H1-T (praktische Entscheidung, sekundär) | Das Zeitgedächtnis spart gegenüber globaler Attention mit explizitem Offset persistenten Kontextspeicher bei weitgehend gleicher Retrieval-Qualität. | D1-L−T0, D0-L−T0 und L16-L−T0 bei 4 Writes, 16 als Stressdiagnostik; seen und holdout je Permutation separat, plus gemessene Bytes und Zeit |
| H-Bind | Explizite multiplikative Key-Value-Bindung erhält bei gleichem State-Bytebudget mehr abrufbare Beziehungen als ein nichtbindender additiver Write. | D0−A0 isoliert Write-Binding; M0-d vs. D0/D1 vergleicht Matrix- und Vektor-Gedächtnis mit gematchtem Zerfall |
| H-Decay | Zerfall beeinflusst Retrieval und erklärt gegebenenfalls einen Teil des Vorteils der Matrixvarianten. | M0-d−M0, ansonsten exakt gleiche Matrixkonfiguration |
| E1 | Ein Modell generalisiert auf längere Sequenzen bzw. ungesehene Lags im Key-Arm (getrennt von A-T-Offset-Interpolation). | Getrennte Tests mit eingefrorenen 512er-Checkpoints bei 2048/8192, nicht Teil von H1/H2 |
| H2a | Queryabhängiges Mode-Gating verbessert das Auslesen des Zustands gegenüber konstanten Modusgewichten. | D1−D1-U; nach erstem D0/D1-Test |
| H3 | Ein kleiner, wiederholt angewendeter latenter Rechenkern verbessert Reasoning pro Rechenzeit. | Zurückgestellt bis nach G2 |
| H4 | Strukturierter Austausch zwischen Teilräumen reduziert reale Datenbewegung oder Rechenzeit. | Zurückgestellt bis nach G2 und Profiling |

Die Prüfung von Primzahlfrequenzen (H5 in v0.1) ist aus dem Pilot gestrichen. Sie kann nur als späteres, gesondert motiviertes Experiment wieder aufgenommen werden.

**Nicht Ziele:** Nachweis physikalischer Theorien, Verifikation von ATG, Implementierung eines neuen Inferenzengines, unmittelbare Skalierung auf ein 27B-Modell oder Training eines allgemeinen LLM vor erfolgreichem Retrieval-Test.

### 1.2 ATG und Abgrenzung der Neuheit

Arithmetic Tensor Geometry (ATG) behandelt unter anderem geometrische Untergrenzen für Kommunikationsaufwand in Tensor-Netzwerken [1, 2]. Die vorliegenden Arbeiten liefern keinen Nachweis für reduzierte GPU-Datenbewegung, eine allgemeine Kapazitätsgrenze von LLMs oder bessere Primzahlfrequenzen. Die Übertragung auf SLRN bleibt eine Designheuristik, keine Anwendung eines bewiesenen ATG-Satzes auf die Hardware.

Der spektrale Zustand gehört mathematisch in die Familie komplexer diagonaler Rekurrenzen (S4D, LRU [3, 4]). Griffin kombiniert bereits lokale Attention mit gated Rekurrenz [5], Mamba-3 verwendet komplexe Zustandsupdates [6], Huginn rekurrente Tiefe [10]. Die Rotation, der Hybrid und die Rekurrenz als Einzelbausteine sind daher nicht neu.

**Zeitadressierung ist ebenfalls bekannte SSM-/Signalverarbeitungstheorie.** Die Legendre Memory Unit (LMU, Voelker/Kajić/Eliasmith 2019 [15]) speichert eine Approximation des zurückliegenden Signals auf einem Zeitfenster in einer Legendre-Basis. HiPPO (Gu et al. 2020 [16], insbesondere LegT) formalisiert Online-Projektionen auf Basisfunktionen. S4 (Gu, Goel, Ré 2022 [17]) nutzt strukturierte Zustandsraummodelle; die generalisierte HiPPO-Theorie (Gu et al. 2023 [18]) leitet unter anderem Fourier-basierte Varianten (FouT, approximierte abgeschnittene Fourier-Basis) her. Das sind reale nahe Vorarbeiten, nicht lediglich Analogien.

Für SLRN gilt in komplexer Schreibweise bei festen Zerfällen und Frequenzen: S_j(t)=Σ_{d≥0} a_j^d exp(iθ_j d) w_j(t−d). Das ist eine diskrete exponentiell gewichtete Fourier-/Laplace-artige Darstellung der History. Der Read exp(−iθ_j Δ) ist ein phasengematchter Decoder. Er bringt den Zielbeitrag in Phase, isoliert ihn aber nicht exakt: andere Writes, Aliasing, begrenzte Modenzahl, unterschiedliche Dämpfungen und gelernte Kanalfaktoren bleiben. SLRN ist keine exakte Implementierung von HiPPO-LegT, FouT oder LMU (deren Basisprojektionen und State-Matrizen unterscheiden sich). Ein positives H2-T ist zunächst eine empirische Bestätigung bekannter Gedächtnisprinzipien in dieser konkreten Hybrid-/Binding-Konfiguration, keine neue Zeitgedächtnistheorie und kein Beweis für ATG.

Bereits im Screening und in der Bestätigung ist eine state-bytematched LMU-/Legendre-Delay-Network-Kontrolle L16-L (2.4b) verpflichtend. Vor einer Neuheitsbehauptung zum Zeitgedächtnis kommen außerdem hinreichend nahe HiPPO/FouT-/S4-artige und ggf. weitere LMU-Kontrollen mit explizitem lagabhängigem Basis-Read auf derselben Aufgabe hinzu; lokale Attention, Offset, dynamisches State-Budget und Trainingsbudget gemeinsam halten, Unterschiede des Payload-Encoders und der Parameterzahl offenlegen. Ein H2-T-Sieg allein ist lediglich eine Reproduktion der bekannten Basisunterschiede. Der Ausdruck "reell vs. komplex" wird nicht als allgemeine wissenschaftliche Schlussfolgerung verwendet. Konkrete offene Forschungsfrage: bringt die Kombination aus explizitem Key-Value-Binding, kompaktem spektralem State und lernbarem Readout unter echten gemischten Key-/Zeit-Abfragen eine bessere Qualität-/Speicher-/Laufzeit-Paretofront als diese etablierten Mechanismen? A-T mit ausschließlich TIME-Key kann diese Neuheitsfrage allein nicht beantworten.

Lineare Attention und Delta-Verfahren verwenden explizite Key-Value-Assoziationszustände [8, 14]. Die Matrix-Baseline M0 ist somit ebenfalls keine architektonische Neuerfindung. Was experimentell interessant bleibt, ist die konkrete Kombination einer multiplikativen Bindung zur Repräsentation der Relationen mit einem kompakten, spektralen Speicher und querygesteuertem niedrig-rangigem Auslesen; gegebenenfalls kann später die mehrfache Abfrage eines pro Token geschriebenen Zustands hinzukommen. Auch diese Kombination ist zunächst nur ein Kandidat für einen Beitrag. Eine Neuheitsbehauptung setzt einen Vergleich mit nahen Vorarbeiten und eine gezielte Literaturanalyse voraus. Die Recherche in v0.9 hat besonders nahe Vorarbeiten identifiziert; sie widerlegt eine Neuheitsbehauptung für die einzelnen Mechanismen, beweist aber weder die Einzigartigkeit noch die Nicht-Einzigartigkeit der exakten SLRN-Kombination.

### 1.3 Prior Art und Konsequenzen für das Forschungsprogramm (Literaturstand 17.12.2026)

| Arbeit | Direkte Überschneidung | Abgrenzung und Konsequenz |
|---|---|---|
| Plate, HRR (1995) [19] | Feste Vektorbreite, Bindung mittels zirkulärer Faltung, Superposition und näherungsweises Unbinding; im Fourier-Raum entspricht die Faltung komponentenweiser komplexer Multiplikation. | Holografisches Binding und VSA/HDC sind bekannte Informationsrepräsentation. SLRN benutzt derzeit reell-koordinatenweises Hadamard-Binding mit gelernten tanh-Faktoren, nicht identische unitäre HRR-Komplexmultiplikation. Kapazität und Crosstalk messen, keine Neuheit des Bindungsprinzips behaupten. |
| Danihelka et al., Associative LSTM (ICML 2016) [20] | Komplexwertiger rekurrenter Vektorspeicher, Key-Value-Binding und inverser/konjugierter Read; mehrere redundante, permutierte Speicherkopien sowie Forget-Gating. | Besonders nahe zu A-K. Kein identischer fester spektraler Lag-Read; eine state-byte-gematchte HRR-/VSA-artige Kontrolle ist vor einer Neuheitsbehauptung für kompaktes Binding erforderlich. Permutierte Kopien zählen vollständig zum Budget. |
| Frady, Kleyko und Sommer (2018) [21] | Orthogonale/unitäre Rekurrenz, Vergessen, zeitliches Sequence Indexing, analytischer Wiener/MMSE-Read und Kapazitätsanalyse. | Direkter Vorgänger von A-T: der Ridge-Lag-Read ist unter geeigneten Eingangs-/Rauschannahmen ein Wiener-Read. H2-T ist Replikation/Integration einer bekannten Basis-/Decoder-Idee, nicht neue Gedächtnistheorie. |
| Fu et al., H3 (ICLR 2023) [22] | Shift-SSM und diagonaler SSM; multiplikative K/V- und Q/State-Interaktion für assoziatives Recall. | Nahe Architekturvorarbeit für SSM + Binding/Readout. Vor weitergehenden Architekturclaims eine passend skalierte H3-artige Referenz prüfen; kein identischer öffentlicher Lag-Ridge-Read. |
| Alam et al., Hrrformer (ICML 2023) [23] | Holografische Key-Value-Interaktionen als Alternative zu Self-Attention, lange Sequenzen. | Andere Aufgaben/Computeform (u. a. Klassifikation), nicht die identische kausale Fixed-State-LM-Architektur. Bestätigt, dass holografisches Retrieval als Attention-Ersatz bekannt ist. |
| Vishwakarma und Agostino, PAM (2026) [24, 25] | Komplexe rekurrente Assoziation, Matrix-Outer-Products und konjugiertes Retrieval, ab v3 struktureller reeller Vergleich SAM. | Besonders nahe und empirisch wichtig: v1 berichtet Probleme des überlagerten Vektor-State; v3 zeigt den Trade-off zwischen synthetischem Binding und Sprachmodell-Loss. Nicht derselbe Byte-Budget-Test, keine explizite öffentliche Lag-Ridge-Abfrage. Matrixkontrolle M0/M0-d ist unverzichtbar. |
| Sridhar und Johansen, Echo (2026) [26] | Spectral Koopman Attention, datenabhängige Kernel-Ridge-Regression und iterativer Retrieval-Filter aus Streaming-Statistiken ohne wachsenden KV-Cache. | Echo speichert Statistiken von O(r²) (plus reale Modell-/Temporärkosten); SLRN nutzt feste, datenunabhängige Lag-Basen und einen kleinen Vektor-State. Kein gleiches Byte-Budget. Echo ist ein direkter praktischer Konkurrent für langfristiges Recall, nicht eine unabhängige Bestätigung von SLRN. |
| Luo et al., MIRA (2026) [27] | IIR-Interpretation rekurrenter Sprachmodelle, reale und komplex-konjugierte Pole, lattice–ladder-Realisierung. | Pole/Phasengeometrie als Architekturhebel bei LLMs ist explizit Gegenstand naher Forschung. MIRA unterscheidet sich von SLRNs festem diagonalem Raster und Ridge-Lag-Read; vor einem Sprachmodell-Claim eine angemessene Pole-/Basis-Kontrolle. |

**Mathematisches Verhältnis zu [21]:** Für einen linearen skalaren History-Kanal x=B u+ε, unkorrelierte zentrierte Eingangskoeffizienten u mit Kovarianz I und additives, unabhängiges Rauschen ε mit Kovarianz λI gilt Cov(x)=BBᴴ+λI und Cov(x,u_Δ)=b(Δ). Die lineare MMSE-Schätzung hat dann c=(BBᴴ+λI)⁻¹b(Δ), bis auf SLRNs zusätzliche RMS-Normierung. Dies erklärt den bekannten Decoder-Kern; die Annahmen gelten nicht notwendigerweise für gebundene gelernte Writes/Gates oder korrelierte Sprachdaten. Der Filtervergleich ist kein universeller Optimalitätsnachweis.

**PAM/SAM – versionsspezifische Evidenz:** In [24] (v1, April 2026) beschreiben die Autoren eine schlechtere Perplexität ihres holografisch gebundenen Vektor-SSM und den Übergang zu komplexen Matrixzuständen. Ein damaliger einzelner ca. 100M-Lauf lag bei PPL 30,0 gegenüber 27,1 für einen gematchten Transformer. [25] (v3, 07.12.2026, eigener Trainingsaufbau) vergleicht PAM mit SAM (Real-Matrix-State, für gleiche Parameterzahl breiter/teilweise zusätzliche Heads) auf WikiText-103 über 5M–100M Parameter: SAM hat durchgehend niedrigeren absoluten Validierungs-Loss (100M: 3,26 vs. 3,56 nats), während PAM in synthetischen Mechanismus-Probes höhere 95-%-Binding-Kapazität (100M: 255,6 vs. 138,9) und geringeres Crosstalk berichtet. Die Autoren extrapolieren einen Schnittpunkt der Loss-Fits bei ca. 4,5B – **nicht gemessen**. Die v1-Zahlen nicht mit dem v3-Sweep kombinieren. Parameterabgleich ist kein Byte-, FLOP- oder Latenzabgleich; die 100M-PAM-Konfiguration besitzt 6×64² komplexe Statewerte pro Layer, nicht SLRNs 128 komplexe Koordinaten. Die Ergebnisse sind Autorenangaben, hier nicht repliziert. Sie begründen den Vergleich, widerlegen aber nicht jede kleinformatige Vektorarchitektur. Der Erfolg eines synthetischen Retrieval-Probes ist insbesondere kein Ersatz für guten Sprachmodell-Loss.

**Echo/MIRA – Evidenzstatus:** Echo [26] berichtet 100 % MQAR bei einer 50M-Konfiguration, 32 Paaren und 4096 Distraktor-Tokens; abweichende Tasks, Zustandsskalierung und Ressourcen verhindern einen direkten Zahlenvergleich mit SLRN. MIRA [27] berichtet im Abstract bessere Trainingsergebnisse und Kontextgeneralisation mit komplexen Poleigenschaften in einem 0,14B-Modell; Ergebnis nicht unabhängig reproduziert, keine unmittelbare Aussage über unseren Lag-Decoder. Für beide zuerst reproduzierbare Quell-/Konfigurationsstände und passende Budgets klären. ATG ist eine Inspiration, kein empirischer oder physikalischer Nachweis für eine dieser Architekturen.

**Prioritäten nach G2 (keine zusätzliche Pflichttrainingskonfiguration im aktuellen 17-Konfigurationen-Screening):**

1. Bei Vektor-State-Floor trotz korrekt implementierter Einzelwrite-Fixtures und besserem M0/M0-d: state-byte-gematchte HRR/Associative-LSTM-artige Vektor-Kontrolle (einschließlich passendem Unbinding) und eine PAM-artige komplexe Matrix-Kontrolle M0-c prüfen. Beispiel für ein Budget: 8×16 komplexe FP32-Paare = 1024 B/Block; Key-/Value-Rang, Dämpfung und Kanalbreite transparent dokumentieren. Write als v kᴴ (bzw. transponierte Konvention), Read mit q; bei q=k Einzelwrite-Parität prüfen. Das ist eine eigene verkleinerte Kontrolle, keine exakte PAM-Reproduktion; reale gematchte Rechteck-/Mehrhead-Alternativen und Parameter-/Compute-Abgleich vor Experiment fixieren.
2. Vor Neuheitsclaims zu Binding/State/Retrieval: HRR-/H3-artige sowie PAM/SAM-artige Vergleichsmodelle unter denselben Fällen und Byte-Budgets; bei größeren Kontexten Echo als datenabhängige spektrale Referenz. Für Zeitarchitektur bleiben Legendre, FouT/S4 und LRU-artige Kontrollen relevant. Für Sprachmodelle zusätzlich MIRA/Pole-Kontrolle und Gated DeltaNet.
3. **Potentieller eigener Beitrag** ist ein belastbarer Qualitäts-/State-Bytes-/FLOP-/Latenz-Paretovergleich eines kleinen, mehrfach adressierbaren Zustands (einschließlich echter gemischter Abfragen in G2-Joint, Abschnitt 9). Nicht ein positives H2-T allein. Latente Iterationen werden nur nach einem separaten Reasoning-Test bewertet. Die konkrete Kombination aus festen Moden, matched Binding/Read, lokalen Fenstern und queryabhängiger Rank-32-Reduktion wurde in der bisherigen Recherche nicht identisch gefunden; Vollständigkeit oder Neuheit ist damit nicht bewiesen.

**Ergänzende Forschungsrichtung (v0.12) – G2-Clifford, möglicher Zusatz, nicht freigegeben, neuer Entscheid nach G2.** D1s komplexe Rotation liegt bereits in Cl⁺(2,0). Unit-Quaternion-Binding in Cl⁺(3,0) und lernbare nichtkommutative Übergänge sind mathematisch mögliche Erweiterungen, aber aufgrund von geometrischem HRR, Geometric Versor Memory, Versor, NC-SSM und HyperSSM [28–38] keine bisher unbesetzten Forschungsfelder. Fairer Byte-Abgleich sowie die Trennung von Binding, fester Phase und inputabhängiger Dynamik sind zentral. Abschnitt 9 beschreibt die Optionen. Der Pilot erhält keinen zusätzlichen Pflichtlauf.

---

## 2. Versuchsdesign und Architektur

### 2.1 Zwei aufeinanderfolgende Experimente

**Experiment A-K – Isoliertes Key-Gedächtnis (zuerst implementieren):**

Alle Modelle erhalten dieselben Ereignisse mit getrennt zugänglichem Key- und Value-Feld. Ein Write-Ereignis enthält Key und Value gemeinsam; damit entfällt die zusätzliche Aufgabe, sie aus getrennten Textpositionen zu lokalisieren. **Das löst aber die Bindung im komprimierten State noch nicht.** Genau diese Relation muss die Write-Operation bewahren. Query-Ereignisse enthalten ausschließlich den abgefragten Key, niemals das Ziel-Value. Ein Filler-Ereignis trägt keine Antwortinformation.

```text
WRITE(A,7) → WRITE(B,3) → FILLER → ... → QUERY(B)
                                             Ziel: 3
```

Der Eingabefunktor verwendet separate trainierbare Key-, Value- und Typ-Embeddings. Bei WRITE werden Key- und Value-Embeddings zusammengeführt (z. B. Konkatenation und gemeinsame lineare Projektion auf d_model); bei QUERY wird ausschließlich der Key mit Typ-Embedding und einer konstanten Nullkomponente für den fehlenden Value verarbeitet. Der gemeinsame Backbone-Eingang ist für alle Varianten identisch definiert. **A0, D0, D1, M0 und M0-d greifen in Experiment A für den Write direkt auf dieselben getrennten Key-/Value-Embeddings zu.** Die Rohfeatures werden über denselben Eingabefunktor pro Modell bereitgestellt; keine Variante besitzt zusätzliche Key-/Value-Felder oder Antwortinformation. Gleiche Modell-Seed-Initialisierung der Feature-Tabellen, danach trainiert jedes Modell seine eigenen Gewichte; Gleichheit des Feature-Zugangs ist keine Behauptung identischer erlernter Embedding-Vektoren. Query-/Read-Feature ist in A für alle Memory-Varianten dasselbe direkte Key-Embedding. Der lokale Residualpfad verarbeitet weiterhin u. Der Unterschied liegt in der Write-/Read-Architektur, nicht darin, wer die getrennten Felder sehen darf. Keine vorab berechnete assoziative Lookup-Tabelle, kein Hash mit Zielwerten und keine Antwort als Input.

**Experiment A-T – Isoliertes Zeitgedächtnis (zweiter, verbindlicher Screening-Arm):**

Alle Writes tragen denselben reservierten Key TIME (kein individueller Schlüssel), unabhängige zufällige Values und reguläre Ereignispositionen. Die Query enthält TIME und einen ausdrücklich angefragten Abstand Δ, jedoch weder Ziel-Value noch die Identität eines Write-Slots. Das Ziel ist der Value an Position t−Δ (Δ in Ereignispositionen). Für den Pilot ist der Abstand als Teil der Aufgabenstellung bekannt, nicht als nachträgliche Information über eine Key-Query.

```text
WRITE(TIME,7) ... WRITE(TIME,3) ... QUERY_OFFSET(160)
                   ↑                     Ziel: 3
                   └── exakt 160 Positionen ──┘
```

Jede Memory-Variante erhält die gleiche Key-/Value-Schnittstelle wie A-K; insbesondere ist a(q) bzw. q der Matrixmodelle aus TIME berechnet und unabhängig von Δ. Alle neun Modellfamilien des Zeit-Arms erhalten dieselbe öffentliche Offset-Information. D1-L und D0-L nutzen zusätzlich denselben analytischen Ridge-Lag-Decoder auf ihren jeweiligen Basen (2.4a). D0 ohne Lag-Decoder bleibt als schwächere Ablation, T0 mit demselben Offset als praktische Referenz. D1-L wird mit beiden festen Frequenzpermutationen separat trainiert; L16-L ist die zusätzliche gekoppelte Legendre-Kontrolle mit demselben Ridge-Lag-Read (zehn Konfigurationen). Der Zeitarm hat eigene Modelle, Manifeste und Lernkurven; die Ergebnisse werden nicht mit A-K gepoolt. Details zur Generierung in 4.2b.

**Experiment B – Erlerntes Key-Value-Binding (erst nach A-K und A-T):**

Gleiche Semantik, aber getrennte Key- und Value-Tokens in einer kausalen Folge:

```text
[WRITE] [A] [7] [WRITE] [B] [3] ... [QUERY] [B]
                                             Ziel: 3
```

Das Modell muss Key und Value selbst binden. Dafür werden die Key-/Value-Features aller Memory-Varianten aus einem bereits lokal kontextualisierten Vektor erzeugt (nach der lokalen Attention desselben Blocks; siehe 2.4). In B haben auch M0/M0-d **keinen** direkten Zugriff auf die versteckten, zusammengefügten Felder aus A. Nur Value-Positionen sind zum Schreiben freigegeben. Ein WRITE-Ereignis umfasst genau drei Positionen; der lokale Radius reicht für dieses Binding. Alle Modelle erhalten denselben Roh-Input, dieselben Typmarker und denselben Loss am Query-Key.

**Positionskonvention:** A verwendet Ereignispositionen, B einzelne Tokenpositionen. Kontextlängen, Distanzen, Speicherbedarf und Trainingsdurchsatz werden in der jeweiligen Einheit angegeben. Events/s ist nicht automatisch mit Sprach-Tokens/s identisch.

### 2.2 Zielarchitektur und kausale Reichweite

```mermaid
flowchart TD
    E[Ereignis oder Token Embedding] --> L[Eine lokale Attention pro Block]
    L --> B[Lokal kontextualisierter Zustand u]
    B --> W[State Write nur an Write Position]
    E -. A: direkte gleiche Key Value Features .-> W
    W --> S[Komplexe diagonale Rekurrenz]
    B --> R[Matched Read: Key Unbinding vor Projektion]
    E -. A: geteilter Key Pfad und oeffentlicher Offset .-> R
    S --> P[Phasenausrichtung nur bei A-T]
    P --> R
    B --> F[Residual und FFN]
    R --> F
    F --> N[Naechster Block oder Antwortkopf]
```

Pilot: **2 Blöcke, eine kausale lokale Attention pro Block, W = 32 inklusive aktueller Position.** Für ein reines lokales Modell mit L Layern und Fenster W beträgt der theoretische maximale rohe Positionsradius:

```text
max_lag = L * (W - 1)
receptive_field = 1 + max_lag

# 2 Blöcke, W=32: maximaler Lag=62, Reichweite=63
# v0.1: 6 Blöcke, W=128: Reichweite=763 (!)
```

Der alte Toy-Aufbau (Trainingslänge 512, Reichweite 763) erlaubte einen rein lokalen Informationspfad durch alle Layer und konnte deshalb H1/H2 nicht sauber identifizieren. Im neuen Pilot sind nahe Queries bei Lag 1–16/31, mittelnahe bei 32–62 und entfernte bei Lag >62. Haupt-Fernbin im Training: 128–255, ergänzt durch größere Lags bis zum jeweiligen Sequenzlimit. In B bezieht sich der Lag auf die relevante Value-Position.

Diese Rechenregel setzt exakt eine kausale lokale Attention pro Block und keine anderen über die Zeit mischenden Operationen voraus. Keine globale Pooling-Operation, keine sequenzübergreifende Normalisierung und kein zusätzlicher zeitlicher Convolution-Pfad. T1 und hybride Varianten haben denselben lokalen Pfad; T0 verwendet globale Attention.

**Funktionale Leckageprüfung:** Verändere ausschließlich das korrekte weit entfernte Value in identischer Sequenz; T1-Logits am Query dürfen sich in FP32 nicht ändern. Eine Änderung eines nahen Inputs muss dagegen nach einem erfolgreichen Nahtraining messbaren Einfluss haben. Dieses Interventionskriterium gilt zusätzlich zur berechneten Reichweite. Ein über Zufallsniveau liegender T1-Fernscore ist ein Warnsignal für Leckage, nicht automatisch ein gutes Modell.

### 2.3 Minimaler spektraler Zustand

Für jeden Gedächtnisblock wird ein Zustand S mit Shape [B, M, C, 2] geführt. Die letzte Achse repräsentiert ein Paar reeller Koordinaten; native komplexe Tensoren sind nicht erforderlich.

```text
S[t,j] = a[j] * R(theta[j]) @ S[t-1,j] + w[t,j]

R(theta) = [[cos(theta), -sin(theta)],
            [sin(theta),  cos(theta)]]
```

Für feste a und theta bei initialem Nullzustand entspricht dies der Summe aller Writes, jeweils zeitabhängig gedämpft und rotiert. Rotation ändert die Lag-Signatur und Interferenz älterer Einträge, stellt aber bei gleicher Dimension kein zusätzliches Speicherbit bereit.

- M = 16 Modi, C = 8 komplexe Kanäle im Pilot.
- Feste Zerfallszeiten: geometrisches Raster von 4 bis 4096 Ereignis-/Token-Schritten.
- Dämpfung pro Modus: a[j] = exp(-ln(2) / half_life[j]).
- Feste Rotationsperioden: geometrisches Raster von 4 bis 4096 Schritten, mit theta[j] = 2*pi / period[j].
- Entkopple Perioden von Zerfallszeiten: kanonische Permutationen P1 (314159) und P2 (271828) mit exakten Arrays aus 2.4a. A-K: P1 primär, P2 wie zuvor Robustheitswiederholung. A-T: beide als verpflichtende Faktoren. Permutationslisten im Run-Manifest ablegen; keine nach Testresultat gewählte Zuordnung.
- State, a, cos/sin und Akkumulation in **FP32**. Bei einer Halbwertszeit von 4096 beträgt a ungefähr 0,999831; BF16 kann diesen Wert auf 1 runden. Mixed Precision erst als separate numerisch geprüfte Ablation.
- Write- und Read-Projektionen mit Rang 32, **definierte und eingefrorene Write-Formel gemäß 2.4**. Die Write-Norm ist pro Write auf höchstens 1 beschränkt; eine Normkontraktion des linearen Teils garantiert bei a nahe 1 trotzdem keine praktisch kleine Gesamtnorm. State-Normen, Write-Normen und Gate-Sättigung loggen.

**D0 vs. D1:** exakt gleiche Anzahl reeller Koordinaten einschließlich beider Komponenten, gleicher Zerfall, gleiche Gates, gleiche Read/Write-Projektionen, gleiche Normalisierung, gleiche Parameterinitialisierung pro Seed. Ausschließlich theta = 0 statt der vorgegebenen Phasen; in A-T gilt dieselbe Alignment-Formel, bei D0 als Identität. Beide verwenden den identischen multiplikativen Bound-Write. Gleiche physischen State-Datentypen und Bytebudgets. Keine Reduzierung von D0 auf die Hälfte der Kanäle. A0 teilt dieselben Faktoren/Gates/Readouts und nichtrotierenden Zerfälle wie D0, unterscheidet sich aber in der *fixierten* separierbaren additiven Write-Formel.

Als zusätzliche Kontrolle D0-I: 2M unabhängig parametrisierte bzw. separat fest initialisierte reelle Zerfallsmodi mit je C reellen Kanälen. Gleiche Gesamtzahl reeller Koordinaten, ähnliche festgelegte Verteilung der Zerfallszeiten. Projektionsstrukturen so weit möglich angleichen; Gate-Freiheitsgrade und Parameterdifferenz gesondert berichten.

### 2.4 Exakter bounded Write, Readout und Referenzschritt

Die Funktion bounded_project_write aus früheren Planversionen ist hier **vollständig spezifiziert**. Sie ist keine freie Implementierungsentscheidung mehr. D0/D1 verwenden eine explizite komponentenweise multiplikative Bindung; A0 ist die additive Abtragung. Diese Definition ändert die Bedeutung von D0/D1 gegenüber v0.3 ausdrücklich: Sie sind nun die fest definierten multiplikativen Vektor-Varianten (entsprechend D0×/D1× in der alten optionalen Roadmap).

**Gemeinsamer Feature-Zugang:**

- Experiment A: k_f = e_key(k), v_f = e_value(v), q_f = e_key(q); die trainierbaren Feature-Tabellen haben dieselbe Dimension d_model=256 und Initialisierung über alle Varianten. Der gemeinsame Backbone erhält dieselben Informationen im Ereignisembedding. Alle State-Varianten verwenden diese getrennten Features am Write bzw. Query unabhängig von u; kein Modell erhält zusätzliche rohe Felder.
- Experiment B: k_f = u, v_f = u an der Value-Position, anschließend unterschiedliche Key-/Value-Generatoren; q_f = u an der Query-Position. Kein verdeckter Zugriff auf ein vollständiges Write-Ereignis. Die unterschiedlichen Projektionen müssen Key und Value aus dem kausalen Kontext lernen. Die Feature-Dimension bleibt gleich.
- Non-Write-Positionen liefern genau Nullwrite (k_f/v_f dann auf Null setzen). Im Toy-Pilot wird der State ausschließlich an gültigen Query-Positionen in den Residualpfad ausgelesen; alle anderen Positionen erhalten einen exakt auf Null maskierten Memory-Beitrag. q_f ist in A das direkte Key-Embedding am Query (A-K: Key-ID, A-T: TIME), sonst Null; in B am Query lokal kontextualisiertes u, sonst Null. Dieser gemeinsame Query-Read-Mask verhindert unterschiedliche Filler-/Nicht-Query-Read-Semantik; das spätere allgemeine Sprachmodell ist hiervon nicht vorweggenommen.

**Bedeutung des Parameters D:** D = 2*M*C = 256 reelle Speicherkoordinaten. Alle Write-Operationen werden in FP32 ausgeführt. Verwende eine parameterfreie RMS-Normalisierung der jeweiligen Features (epsilon=1e-6) vor den Projektionen. Für D0/D1/A0 sind die Key- und Value-Faktoren separat niedrig-rangig parametrisiert:

```python
# U_k1/U_v1: [rank=32, d_model=256]
# U_k2/U_v2: [D=256, rank=32], keine Biases
a = tanh(U_k2(U_k1(rmsnorm_fixed(k_f))))
b = tanh(U_v2(U_v1(rmsnorm_fixed(v_f))))

# D0 und D1: explizite separierbare Tensor-/Hadamard-Bindung
w_mul = (a * b) / sqrt(D)

# A0: exakt gleiche Faktoren, additive Einzelrepräsentationen
w_add = (a + b) / (2 * sqrt(D))

w = write_allowed * chosen_write
w = w.reshape(B, M, C, 2)
```

Beide Writes haben deterministisch ||w||₂ ≤ 1. Kein zusätzlicher inputabhängiger Gate, kein Clipping und keine alternative Write-Funktion im Haupttest. Initialisierung: für alle vier Matrizen unabhängige Nullmittelwert-Normalverteilung mit Standardabweichung 1/sqrt(fan_in); für A0/D0/D1 identische Matrizen beim selben Seed. Normalisierung und Skalierung bleiben gleich, auch wenn die tatsächlich gemessenen Write-Normen abweichen. RMS-Write-Amplitude pro Variante erfassen; falls sie stark divergiert, ist eine vorab definierte spätere amplitude-gematchte Kontrolle zulässig, nicht die unbemerkte Änderung der Hauptkonfiguration.

Der Write ist **additiv in der State-Recurrence**, aber multiplikativ in den Key-/Value-Features. A0 dagegen ist ohne Interaktion der Faktoren: Ein separables Summieren der beiden Merkmale. Bei unveränderter Zeitdynamik und genauem Faktorzugang isoliert D0−A0 die Write-Form (einschließlich ihrer Nichtlinearität/Skalierung). Unterschiedliche typische Amplituden als mögliche Nebenwirkung separat diagnostizieren. D1−D0 isoliert Rotation. Die elementweise Bindung ist keine Garantie für verlustfreies Retrieval.

**Readout der Vektorvarianten (v0.5: matched Binding/Unbinding):**

Ein Gate über 16 Modi kann keine beliebige Key-Maske über 256 Koordinaten ersetzen. Der in v0.4 definierte Readout projizierte den gebundenen State vor dieser Interaktion auf Rang 32; ein späterer FFN kann dadurch verlorene Information nicht zuverlässig rekonstruieren. Jetzt gilt: erst optionale Phasenausrichtung, dann schlüsselabhängige elementweise Korrelation, dann Mode-Gating und Projektion.

Die Query durchläuft **dieselben beiden Key-Matrizen U_k1/U_k2 wie der Write**, keine separate Query-Projektion und keine neuen Binding-Parameter. Der Readout ist für A0/D0/D1 identisch definiert, einschließlich des gematchten Key-Schritts bei A0. Damit vergleicht D0−A0 die Write-Form und nicht einen zusätzlichen queryabhängigen Read.

**Öffentliche Lag-Features:** Für alle neun Modellfamilien wird in A-T an einer gültigen Query `ell = (1, Δ/512, log1p(Δ)/log(513))` in FP32 berechnet. An allen anderen Positionen und in A-K/B ist ell exakt null. Eine gemeinsame biasfreie trainierbare Projektion W_off: 3→256 wird zum Ereignisembedding am Backbone-Eingang addiert (dasselbe Modul und dieselbe Initialisierung pro Variante). A0/D0/D1/D0-L/D1-L und L16-L verwenden zusätzlich dieselben drei Features im Gate; W_gate hat für alle Varianten Inputdimension 259, Ausgabe 16. Inaktive Offset-Gewichte bei A-K/B separat berichten. q_f selbst bleibt das Key-Feature ohne Offset in A. Keine absoluten Zielpositionen, Ziel-Lags oder Write-IDs aus den Evaluationsmetadaten an das Modell übergeben.

```python
# q_f: Key-Embedding der öffentlichen Query (A), bzw. u (B)
a_q = tanh(U_k2(U_k1(rmsnorm_fixed(q_f))))  # [B, D], tied weights
# state ist S_t nach dem Update an der Query-Position t.
# A-K / B: kein Ziel-Lag bekannt; niemals Oracle-Alignment.
aligned = state
if task == "A-T" and variant in ("D0-L", "D1-L"):
    # c aus derselben analytischen Ridge-Lösung in beiden Varianten.
    # Multiplizieren der reellen Paare mit conj(c_j); keine zusätzliche Rotation!
    aligned = complex_scale_fp32(state, ridge_lag_weights(public_lag).conj())
elif task == "A-T" and variant == "D1-T-phase":
    # Optionale v0.6-Ablation: nur Phase ausrichten.
    aligned = rotate_fp32(state, -public_lag[:, None] * theta[None, :])
matched = aligned * a_q.reshape(B, M, C, 2)
gate_in = concat(rmsnorm_fixed(q_f), ell, dim=-1)
gate = softmax(W_gate(gate_in), dim=-1)  # [B, M]
weighted = gate[..., None, None] * matched
read = W_read_b(W_read_a(flatten(weighted)))
```

W_gate liefert 16 Modusgewichte, W_read_a/-b sind Rang-32-Faktoren. Parameter, Initialisierung, Shapes und Masken sind zwischen A0/D0/D1/D0-L/D1-L gematcht. Für D0-L ist c reell; die komplexe Multiplikation reduziert sich auf signierte Skalierung und kommutiert mit Unbinding. Bei D1-L muss sie davor liegen. Batch-weise Lags werden auf Modus-/Kanalachsen gebroadcastet; keine B×B-Mischung. Für D1-U ausschließlich die Gate-Gewichte durch 1/M ersetzen, **nicht** das Unbinding oder bei der entsprechenden Zeitarm-Variante die Lag-Kompensation bzw. Ridge-Dekodierung entfernen. Alle Vergleiche behalten denselben 1024-B-State; Query- und Phasentensoren sind temporär, ihre Rechen- und Speicheraufwände trotzdem messen.

Der Term a(q) ⊙ a(k) ist eine Korrelation, keine exakte Inverse für die trainierbaren tanh-Faktoren. Bei einem isolierten nichtrotierenden Write und q=k ergibt er vor Gate/Projektion je Koordinate im Modus j den Term a_decay[j]^Δ · a(k)^2 ⊙ b(v)/sqrt(D) (a_decay auf die jeweiligen Moduskoordinaten gebroadcastet). Bei bipolaren Testfaktoren ±1 reduziert sich a(k)^2 auf 1. Für tanh-Faktoren bleiben Abschwächung und Crosstalk; keine Division durch kleine Key-Koordinaten. Diese Eigenschaft wird vor dem Training analytisch und per Fixture geprüft.

**Warum die zwei Aufgaben unterschiedliche Phasenvorhersagen haben:** Ein Write an Position s trägt zur Query t in Modus j den Term a_j^(t−s) · R((t−s)θ_j) w_s bei. In A-K ist t−s unbekannt. Unbinding allein entfernt R nicht, und Rotation kann die ausgerichteten Value-Faktoren je Lag verzerren. Erwartung H2-K: kein Vorteil oder Nachteil; kein Unmöglichkeitsbeweis, denn gelernte Readouts könnten stabile Codes finden. In A-T ist Δ öffentlich. R(−Δθ_j) richtet exakt den Ziel-Write aus; ein anderer Write an s' behält die relative Phase R((t−s'−Δ)θ_j). Damit kann Interferenz über die Modi besser getrennt werden. Dämpfung bleibt unverändert, insbesondere keine Normalisierung durch a_j^Δ und keine zeitabhängige Zielwertinformation. Ob die komplexe Basis mit **derselben** Ridge-Dekodierung wie die reelle Basis besser unterscheidet, ist Gegenstand von H2-T. Plain Phase-Alignment ist nicht der Hauptdecoder: es ignoriert Amplituden und Nebenkeulen. D1-T-phase (v0.6) und D1-T-noalign sind optionale, separat trainierte Ablationen, die Phasenausrichtung und Ridge-Effekt weiter trennen. Ein Vorsprung nur gegenüber dem einfachen D0 ist mechanistisch informativ, weil alle TIME-Writes dieselbe Key-Maske tragen; er ist kein bestandener Haupttest.

Referenz-Pseudocode für A0/D0/D1 und die L-Varianten (Shapes verkürzt):

```python
x = rmsnorm(h_in)
q_local, k_local, v_local = local_projections(x)
kv = append_once_and_trim(kv_prev, k_local, v_local, window=W)

# Einschließlich aktueller Position, ausschließlich kausal.
u = h_in + local_attention(q_local, kv)

# In A aus identischen getrennten Rohfeatures,
# in B aus lokal kontextualisiertem u.
k_f, v_f, q_f = shared_feature_interface(stage, raw_fields, u)
a_feat = tanh(U_k2(U_k1(rmsnorm_fixed(k_f))))
b_feat = tanh(U_v2(U_v1(rmsnorm_fixed(v_f))))
w = ((a_feat + b_feat) / (2 * sqrt(D)) if variant == "A0"
     else (a_feat * b_feat) / sqrt(D))
write = write_allowed * reshape(w, B, M, C, 2)

# theta=0 bei A0/D0/D0-L; fest permutierte Phasen bei D1/D1-L und Decoderablationen.
# Zeitupdate auch auf Query/Filler, aber dort write=0.
state = rotate_decay_fp32(state_prev, a_decay, theta) + write

memory = query_allowed * spectral_read(q_f, state, ell, task, public_lag)
z = u + memory  # W_read_b projiziert auf d_model; keine weitere Mix-Operation
z = z + ffn(rmsnorm(z))
return z, state, kv
```

T1 endet ohne Memory-Zweig, mit demselben lokalen und FFN-Pfad. T0 verändert nur das Fenster zu globaler kausaler Attention. Im Experiment B kann u am Value-Token den unmittelbar vorhergehenden Key sehen; beide generieren daraus ihre Key-/Value-Faktoren. In A ist kein aus u gelernter Binding-Parser Voraussetzung.

Training/Prefill: u bzw. rohe Features für diesen Schritt sind unabhängig vom eigenen State nach dem Read. Die Recurrence bleibt bei festen Zerfällen und Phasen affin und als assoziativer Scan ausführbar:

```python
def compose(later, earlier):
    A2, b2 = later
    A1, b1 = earlier
    return A2 @ A1, A2 @ b1 + b2
```

A ist blockdiagonal aus skalierten 2×2-Rotationen; bei A0/D0 ist die Rotation die Identität. Keine dichte A-Matrix materialisieren. Beginne mit sequentieller FP32-Referenz, dann Chunk-Scan. Der naive Python-Loop ist nur Korrektheitsreferenz.

**Grenze des Ansatzes:** Additive Writes allein garantieren keine Key-Value-Bindung. Bei einem separablen Write und gleicher zeitlicher Gewichtung erzeugen (A→7, B→3) und (A→3, B→7) mathematisch denselben aufsummierten Write. Zeitabhängige Gewichtung kann Unterschiede erhalten; deshalb ist eine generelle Unmöglichkeit auch für A0 nicht bewiesen. A0 kontrolliert fehlendes explizites Binding. Elementweise Multiplikation in D0/D1 bietet eine direkte Interaktionsstruktur, aber kein garantiert kollisionsfreies Wörterbuch. Bei Bodenbedingungen erst Kapazitätskurve, Write-Amplituden und Matrixkontrollen auswerten, statt H2 zu verwerfen.

Weder ein additiver noch der definierte multiplikative Write unterstützt automatisch schlüsselselektives Löschen. Overwrite ist eine getrennte Diagnose, keine vorausgesetzte Fähigkeit.

### 2.4a D0-L und D1-L – derselbe analytische Ridge-Lag-Decoder auf reeller und komplexer Basis

**D0-L** hat die θ=0-Rekurrenz von D0, **D1-L** die komplexe Rekurrenz von D1. Identische 16 Modi, 8 Kanalpaare, a_j, Projektionen, Parameter, Gates, Key-Unbinding, Write-Dynamik, FP32-State und 1024 B/Block. In beiden Modellen erhält der Read dieselben öffentlichen Lags. Keine Daten über Zielpositions IDs, Write-Positionen oder Values. Der Hauptunterschied ist θ; der Lag-Decoder folgt in beiden Fällen **derselben** mathematischen Konstruktion und Normierung.

Für das feste Raster d=0,…,511, mit komplexen Paaren geschrieben:

```text
b_j(d) = a_j^d exp(i θ_j d),     j=1,…,16
B      = [b(0),...,b(511)]       # [16,512], complex128
G      = B @ Bᴴ
λ      = 1e-3 * real(trace(G)) / 16
c(Δ)   = solve(G + λ I, b(Δ))
c_norm = c / sqrt(mean(abs(c)^2))
h_Δ(d) = c_normᴴ b(d) / 16
```

c ist die Ridge-Lösung von min_c ||Bᴴ c − e_Δ||₂² + λ ||c||₂², äquivalent zur Minimierung der komplexen Filterantwort gegenüber einem reellen Einzeltap (Konjugat der Zielfunktion). θ=0 ergibt exakt den reellen v0.6-Decoder D0-L (bis auf Rundung, c ist reell). Die Größe λ hängt nur von der bekannten Basis ab; da |exp(iθd)|=1, ist trace(G) identisch für beide Basen und alle Permutationen. RMS-Normierung begrenzt |c_norm,j|≤4 und gleicht die mittlere quadratische Multiplikatorstärke ab, nicht die tatsächliche Signalamplitude oder SNR. Kein nachträgliches Teilen durch a_j^Δ und keine frequenzabhängige Sonderregularisierung im Haupttest. Eine separate gemeinsame Decay-Normalisierung/Whitening-Ablation für **beide** Basen kann später präregistriert werden; nicht zusätzlich in diesem Pilot.

```python
# Basis aus bekannten Decays und Phasen, keine Daten. Komplex128, Setup auf CPU.
# a_fp64/theta_fp64: aus dem festgelegten Raster (State-Update FP32).
d = arange(512, dtype=float64)
B = (a_fp64[:, None] ** d[None, :]) * exp(1j * theta_fp64[:, None] * d[None, :])
G = B @ B.mH
lam = 1e-3 * trace(G).real / 16
chol = cholesky(G + lam * eye(16, dtype=complex128))
# Query: public_lag steht im Input; kein indexierter Zielwert oder State-Metadatum.
# Berechnung am gewünschten Lag, auch für Offsets außerhalb des trainierten Sets.
b = (a_fp64[None, :] ** public_lag[:, None]) * exp(1j * theta_fp64[None, :] * public_lag[:, None])
c = cholesky_solve(b.T, chol).T # [batch,16]; T = Transpose, hier NICHT Konjugation
c = c / sqrt(mean(abs(c)**2, dim=-1, keepdim=True)).clamp_min(1e-12)
# FP32-Read: für jedes Moduspaar beide Komponenten transformieren.
c_re, c_im = c.real.float(), c.imag.float()
x, y = state[..., 0], state[..., 1]  # [batch,16,8]
aligned = stack((c_re[..., None]*x + c_im[..., None]*y,
                 c_re[..., None]*y - c_im[..., None]*x), dim=-1)
matched = aligned * a_q.reshape(BATCH, M, C, 2)  # erst jetzt Unbinding
```

Anders als bei D1-T-phase ist die komplexe Gewichtung nicht nur eine Rotation: sowohl Phase als auch Betrag ergeben sich aus der Ridge-Inversion. Kein zusätzliches R(−Δθ) anwenden, da c die gewünschte Phase bereits kodiert. Nachfolgend bei beiden Modellen derselbe W_gate, derselbe Rank-32-Read und dieselben Masken. Uniforme Gates sind nur eine analytische Fixture bzw. gesonderte Ablation, nicht die Trainingshauptkonfiguration. Ein symmetrischer Cholesky-Solve ist auf Hermitesche Matrix verallgemeinert; native Complex128 ist für Setup/Referenz zulässig, die GPU-Implementierung kann reell blockweise realisieren, muss aber dieselbe Lösung reproduzieren. Konstanten (maximal 4096 B für einen 16×16 complex128-Faktor, auch D0-L per gemeinsamem komplexen Code; bei identischen Decays/Phasen zwischen Blöcken/Sequenzen teilbar), temporäre Query-Gewichte und Setup/Latenz zählen separat. Kein zusätzlicher dynamischer Sequenz-State. Für Performance-Tests darf eine deterministische, auf dem **gesamten 0–511-Raster** vorab berechnete Tabelle der FP32-Koeffizienten verwendet werden, aber nur wenn beide Varianten dieselbe Tabelle-Strategie verwenden und alle statischen Bytes (512×16×2×4=65536 B je eindeutiger Basis) ausgewiesen werden. Kein testoffsetspezifischer Cache, keine Antwortdaten. Reference-Solve verpflichtend; keine nachgeänderte λ-Wahl.

**Fixierte Frequenzpermutationen, kein Gewinner-Picking.** Halbwertszeit-Raster H=geomspace(4,4096,16), Perioden-Raster P=geomspace(4,4096,16), beide aufsteigend inkl. Endpunkte. Ordne P[perm] den in H-Reihenfolge nummerierten Modi zu. Exakte Regel: numpy.random.default_rng(seed).permutation(16), PCG64; die folgenden Arrays sind kanonisch (0-basiert, nicht invers). Damit bleibt die bereits vorab angegebene A-K-Permutation unverändert konkretisiert, A-T zielt auf beide als getrennte feste Faktoren.

| Kennung | Seed | kanonische Permutation |
|---|---:|---|
| P1 | 314159 | [10,15,9,12,3,4,14,2,6,13,5,8,11,1,0,7] |
| P2 | 271828 | [5,8,10,1,15,4,3,12,13,6,0,2,9,11,7,14] |

D1-L-P1 und D1-L-P2 sind verpflichtende eigenständige Trainingskonfigurationen in A-T bereits beim Seed-11-Screening, jeweils dieselben Daten, Seed-Initialisierung und Endbudgets; D0-L wird pro Trainingsseed einmal trainiert und in beiden Kontrasten gepaart. P1 und P2 werden bei allen Bestätigungsseeds gekreuzt. Das ist keine zusätzliche Zufallswiederholung derselben Architektur: Die Zuweisung eines θ zu einem langlebigen Modus ändert die Lag-Basis. Keine nach Testresultat geänderte Zuordnung. Insbesondere keine Auswahl des besseren Filters als einziger Haupttest. Ein diagnostisch optimiertes Perioden-/Zerfall-Assignment wäre später eine eigene, vorab festgelegte dritte Architekturvariante mit eigenem Budget.

**Präregistrierte Filterdiagnostik und numerische Vorhersage vor dem Training.** Für alle sieben Fern-Offsets und Nah-Offsets jedes Filters (D0-L, D1-T-phase-P1/P2, D1-L-P1/P2) berechnen und archivieren: h_Δ(d) für d=0…511 mit identischen skalaren komplexen Writes in allen Modi und uniformem Gate, h_Δ(Δ), cond(G), cond(G+λI), Re(h(Δ±1))/Re(h(Δ)), komplexe Nachbarbeträge |h(Δ±1)|/|h(Δ)|, Peak-Lag, größter Nebenkeulenbetrag max_{d≠Δ}|h(d)|/|h(Δ)|, entsprechenden Wert für |Re h|, jeweils auch ausschließlich zulässige Writes d≥1, Betrag bei d=0, jüngste Lags 1…31, RMS der Nebenkeulen und Breite des Hauptmaximums. d=0 dient als mathematische Diagnose, kann im eigentlichen A-T nicht eintreten (die Query schreibt nicht); bei t<511 sind nur Lags 1…t erreichbar. Konditionszahl der nahezu singulären unregularisierten reellen Gram-Matrix ist Rundungs- und LAPACK-abhängig; Vergleich der regularisierten Basis ist stabiler.

**Reproduzierbarer NumPy-FP64-Algebracheck, 16.12.2026 (keine Trainings-/Testfälle, keine Modellmessung):** Exakt obiges Raster, beide kanonischen Permutationen, λ-Formel, RMS-Norm und h geteilt durch 16. Die Tabelle gibt Min–Max über die sieben Fern-Offsets 128,144,160,176,192,208,224 und bei Nachbarn beide Seiten an. Phase-only c_j=exp(iθ_j Δ) als v0.6-Abtragung. D0-L real; bei komplexen Filtern kann Im(h) ebenfalls in die beiden reellen State-Koordinaten gelangen, daher ist der Betrag die relevante konservative Diagnose, während Re(h) die vom Reviewer berichtete Projektion ergänzt.

| Filter | Re-Nachbar / Ziel | Betrags-Nachbar / Ziel | max. Betrags-Nebenkeule / Ziel, 0…511 | max. Betrags-Nebenkeule / Ziel, 1…511 | Zielgain | RMS Nebenkeulen (d≥1) / Ziel |
|---|---:|---:|---:|---:|---:|---:|
| D0-L | 0,997–1,003 | 0,997–1,003 | 1,010–1,031 | 1,010–1,031 | 0,023–0,028 | 0,505–0,604 |
| D1-T-phase P1 | 0,779–0,805 | 0,844–0,862 | 0,889–1,325 | 0,851–1,325 | 0,400–0,474 | 0,333–0,414 |
| D1-T-phase P2 | 0,866–0,870 | 0,891–0,896 | 0,978–1,209 | 0,896–1,209 | 0,400–0,474 | 0,402–0,452 |
| D1-L P1 | 0,837–0,858 | 0,877–0,898 | 0,877–0,898 | 0,877–0,898 | 0,103–0,144 | 0,273–0,314 |
| D1-L P2 | 0,840–0,857 | 0,874–0,887 | 0,879–0,896 | 0,879–0,896 | 0,056–0,123 | 0,296–0,347 |

D0-L: reguläre Konditionszahl ~1,51×10⁴, Peak-Lag an Δ=176 liegt bei d=160. D1-L: nach Regularisierung cond≈3,07×10³ (P1) bzw. 4,85×10³ (P2). d=0 bei Plain Phase P1/P2 hat Betragsverhältnis bis ~1,14, bei Ridge sinkt es auf höchstens ~0,37 bzw. ~0,35. Die Realteil-Nebenkeulen der v0.6-Filter liegen in dieser Berechnung bei P1 ungefähr 0,81–1,01, P2 0,87–0,96; unterschiedliche Definition (Realteil vs. Betrag, max über zulässige Lags bzw. alle d) erklärt, warum das nicht immer exakt die Reviewer-Zahlen sind. Alle Rundungswerte ausschließlich als numerische Basisdiagnose; der alte v0.6-Algebracheck verwendete eine ungemittelte Filterantwort, in v0.7 sind Gain-Werte durch 16 geteilt.

**Primäre algebraische Vorhersage für N=2/4: Cross-Candidate-Interferenz.** Die bei diesen Lasten erzwungenen, gleichberechtigten Kandidaten liegen im selben Abfrage-Set, nicht an Δ±1. Definiere für Split Q, jedes geordnete Paar Δ,d∈Q, d≠Δ,

```text
R(Δ,d) = abs(h_Δ(d)) / abs(h_Δ(Δ))
CC_med(Q) = median_{Δ∈Q,d∈Q,d≠Δ} R(Δ,d)
CC_max(Q) = max_{Δ∈Q,d∈Q,d≠Δ} R(Δ,d)
```

h_Δ ist die uniforme skalare Referenzantwort aus 2.4a bzw. 2.4b. Seen Q={128,160,192,224} umfasst 12 geordnete Paare, Hold-out Q={144,176,208} sechs. Alle Paare vorab gleich gewichten (bei symmetrischer Kandidatenwahl ist die marg. Verteilung der anderen Kandidaten gleich). Die vollständige nicht gerundete Δ×d-Matrix, Median/Maximum und optional RMS je Ziel speichern; Nah-Split separat. Für N=2/4 primäre Filterdiagnose CC_med/CC_max; Δ±1 und übrige Lags sind weiterhin relevante sekundäre Diagnostik für zufällige Distraktor-Writes ab N=4. Für m=3 zusätzlich die erwartete Summenleistung der zwei Konkurrenzantworten des uniformen Modells berichten, ohne daraus Accuracy zu behaupten.

**Reproduzierbarer Vorabcheck in NumPy/SciPy FP64, 17.12.2026:** identische Raster, Permutationen und Ridge-Regel wie v0.7; die zusätzliche Legendre-Basis aus 2.4b. Rundung auf drei signifikante Ziffern. Gain = |h_Δ(Δ)|, Min–Max über alle sieben Fern-Offsets; bei L16-L Eingangsnorm-Konvention aus 2.4b beachten.

| Filter | Seen CC_med | Seen CC_max | Hold-out CC_med | Hold-out CC_max | Zielgain |
|---|---:|---:|---:|---:|---:|
| D0-L, nichtrotierende Exponentialbasis | 0,879 | 1,001 | 0,897 | 0,997 | 0,023–0,028 |
| D1-L P1 | 0,321 | 0,459 | 0,417 | 0,460 | 0,103–0,144 |
| D1-L P2 | 0,444 | 0,606 | 0,505 | 0,578 | 0,056–0,123 |
| D1-T-phase P1 (nur Diagnose) | 0,421 | 0,569 | 0,512 | 0,567 | 0,400–0,474 |
| D1-T-phase P2 (nur Diagnose) | 0,580 | 0,687 | 0,614 | 0,685 | 0,400–0,474 |
| **L16-L, Legendre/LMU** | **0,151** | **0,266** | **0,156** | **0,208** | 0,033–0,052 |

Die algebraische Prior-Erwartung ist damit D1-L besser als D0-L auf den zulässigen Zeitkandidaten (nicht eine Überraschung), P1 besser als P2 in CC_med, und L16-L auf genau diesen registrierten, in 32er-Schritten angeordneten Offset-Gittern hinsichtlich CC_med/CC_max besser als beide — trotz niedrigen absoluten Gains. Diese Rangfolge ist **abstandsabhängig**, siehe 2.4c; sie ist keine allgemeine Auflösungsüberlegenheit und nicht einmal für alle größeren Abstände monoton. D0-L dürfte bei den niedrigen Lasten nahe dem Kandidaten-Rater aus 4.2b liegen, **falls** die trainierbaren Kanäle/Gates die starke Überlagerung nicht kompensieren und Kandidatenwerte grundsätzlich rekonstruierbar sind. Diese 50,20 % (N=2) bzw. 33,59 % (N=4) sind ausdrücklich keine mathematische Obergrenze des Modells. Die Kandidatenantworten sind nicht in allen Paaren gleich 1; das Modell kann auch andere Eigenschaften lernen. D0-L−D0 prüft, ob die Ridge-Regel praktisch hilft, schadet oder durch gelernte Komponenten ersetzt wird. P2s Ridge-Cross-Candidate-Selektion ist schlechter als die Plain-Phase-P1-Selektion; dennoch nicht nachträglich eine Permutation oder Decodervariante auswählen. Die Gain-Diagnose verhindert eine Fehldeutung von Ridge-Floor als generelles Basisversagen. Keine Trainingsdaten, keine Modell-Accuracy: hierfür wurden ausschließlich bekannte Basisfunktionen ausgewertet.

**Gain- und Interferenzmessung am trainierten Modell (Pflicht, getrennt nach Seed, Permutation, Split, N und Δ):** Je Block und gültigem Query bis zu einer vorher fixierten Stichprobe von 1024 gepaarten Eval-Sequenzen je primärer Testzelle (falls weniger vorhanden, alle) protokollieren: Normverteilung der Writes (auch Ziel und Kandidaten), State-Norm unmittelbar vor Read, RMS- und Max-Gewichte, Gate-Verteilung/Entropie, Norm nach Lag-Read, Unbinding und Rank-32-Projektion, lokale Residual-Norm und Verhältnis Memory/Residual. Rekonstruiere in einer separaten Offline-FP32/FP64-Diagnose aus den tatsächlich ausgeführten, während des Forward geloggten Writes jeden Beitrag zur linearen Recurrence am Query-Zeitpunkt (bei L16-L über A_d^lag; bei D0/D1 über Decay/Rotation). Mit den **eingefrorenen tatsächlichen Query-Faktoren/Gates** durch den linearen Teil des jeweiligen Readouts rechnen; Target-Beitrag z*, Summe der anderen zulässigen Kandidaten z_C und übrige Distraktoren z_R getrennt. Normen, Zielgain ||z*||/(||w*||+eps), Verhältnis ||z_C||/(||z*||+eps), ||z_R||/(||z*||+eps), individuelle Kandidaten-/Zielverhältnisse, kombinierte Interferenz und Winkel/Korrelation der Beiträge vor/nach der Projektion speichern; epsilon=1e-8, bei praktisch Nullziel separat kennzeichnen. Für jeden Block die realen Writes/Features verwenden, nicht behaupten, dass spätere Blockinputs unverändert blieben, wenn ein früherer Write interveniert worden wäre. Algebraische Zerlegung ist hier Diagnose eines festgehaltenen Forward, keine kausale Attribution des ganzen Netzes. Query-Oracle und geloggte Ziel-IDs dürfen ausschließlich das Offline-Auswerteskript nutzen, niemals Forward oder Training. Bei schlechtem Gain trotz guter relativer Cross-Candidate-Werte zuerst Ziel-/Write-/State- und Residual-Normen sowie Einzelwrite-Rekonstruktion prüfen, statt "Decoder versagt" zu folgern. Bei hohen Interferenzverhältnissen trotz gutem analytischem Filter erlernte Kanalfaktoren/Gates prüfen. Keine nach Testresultat geänderte Decoder-Normierung.

**Vorhersage vor Training:** Plain-Phase hat bessere nahe Lag-Unterscheidung als D0-L, aber wegen Decay und Alias-Nebenkeulen bei älteren Ziel-Writes schwache Selektion (einige jüngere Writes können stärker als der Zielbeitrag sein). Ridge unterdrückt die stärksten entfernten Nebenkeulen, in beiden Permutationen bleiben Nachbarantworten jedoch groß (~0,87–0,90 des Zielbetrags) und der Zielgain sinkt, vor allem P2. Daher weder perfekte zeitliche Selektion noch vorausgesetzter praktischer Vorteil bei N=16. Bei N=2/4 trennt die komplexe Basis die erzwungenen Kandidaten erwartbar besser als D0-L; die stärkere reale Legendre-Kontrolle macht eine ernsthafte Konkurrenzprüfung möglich, H2-T bleibt eine eingeschränkte Replikations-/Integrationshypothese; N=8/16/32… ist sekundärer Kapazitäts-/Floor-Test. Vor Training vorab gesondert erwartete Trends für N, Lag und Nähe jüngerer Distraktoren protokollieren; nach Training gleiche Diagnostik mit beobachteten Write-Normen, Key-Faktoren, Gates und Ziel-/Interferenzsignal. Der skalare Filter ist eine reine Idealdiagnose (gleiche Kanäle/Writes über Modi): unterschiedliche erlernte Kanalfaktoren und Mode-Gates können die zusammengesetzte Antwort verbessern oder verschlechtern. Weder Ridge-Filter noch diese Zahlen garantieren Recall oder weisen eine Modell-Accuracy nach. Zweite Permutation besitzt selbst nach Ridge einen anderen Gain und Crosstalk; Modalzuordnung ist ein expliziter Versuchsparameter.

**Fairness der Befunde:** D1-L−D0-L Hauptvergleich derselben Dekodierregel bei unterschiedlicher Basis, nicht Plain-Phase vs. Ridge. D0-L−D0 ist sekundär. Falls später nötig D1-L−D1-T-phase bzw. −D1-T-noalign bei gleichem θ, Budget und Features; isoliert den Decoder. Die neue L16-L-Kontrolle ist Pflicht schon im Screening, nicht erst vor einer Neuheitsbehauptung. Vor weitergehenden Vorteilsaussagen gelten T0 und weitere byte-matched LegT/FouT/S4-Vergleiche aus 1.2.

### 2.4b L16-L – verpflichtende Legendre-/LMU-Kontrolle in A-T (1024 B/Block)

L16-L benutzt ein reales gekoppeltes Legendre Delay Network (LDN, lineare Memory-Komponente der LMU [15], Gleichungen 1–4), Ordnung 16, Zeitfenster T=512 Ereignisschritte, ZOH diskretisiert mit Schrittweite 1. Kein zusätzlicher Ringbuffer, keine gespeicherten alten Writes, kein Oracle im Forward. Die orthogonal skalierte Legendre-Basis kontrolliert die schlecht konditionierte, rein exponentielle D0-Basis. Nicht behaupten, die tatsächlich diskretisierte, endliche LMU-Basis sei exakt orthogonal oder trenne jeden Lag. Gemessen wird die **tatsächliche Impulsantwort** der Rekurrenz; L16-L ist eine spezifische LMU-inspirierte Hybridbaseline, keine vollständige Reproduktion einer originären LMU-Netzarchitektur.

Mit i,j=0,…,15, r_i=sqrt(2i+1), in orthonormal skalierten Koordinaten (diagonale Ähnlichkeitstransformation der LMU-Formel [15]; d/dt der Memory über Fenster T):

```python
# Setup in NumPy/SciPy float64, pro Basis einmalig:
i = np.arange(16)
r = np.sqrt(2*i+1)
diff = i[:,None] - i[None,:]
sign = np.where(diff < 0, 1.0, (-1.0)**diff)
A_c = -r[:,None] * r[None,:] * sign / 512
b_c = r * (-1.0)**i / 512
aug = np.zeros((17,17))
aug[:16,:16], aug[:16,16] = A_c, b_c
exp_aug = scipy.linalg.expm(aug) # ZOH, dt=1
A_d = exp_aug[:16,:16]
b_d = exp_aug[:16,16]
# Fixe Input-Normierung; der Input-Impuls hat Frobenius-Norm <=1.
b_d = b_d / np.linalg.norm(b_d)
B_L = np.empty((16,512))
B_L[:,0] = b_d
for d in range(1,512):
    B_L[:,d] = A_d @ B_L[:,d-1]
# Gleiches Ridge-Verfahren und RMS-Normierung wie 2.4a,
# mit B_L statt der Exponentialbasis:
G_L = B_L @ B_L.T
lambda_L = 1e-3 * np.trace(G_L) / 16
chol_L = np.linalg.cholesky(G_L + lambda_L*np.eye(16))
# Query: c(Delta) = solve(G_L+lambda_L*I, B_L[:,Delta]), dann RMS=1.
# Bei Tabellenvorberechnung gleicher 512er Grid / gleiche FP32-Strategie
# wie D0-L/D1-L, alle statischen Bytes loggen.
```

Der Impuls-Grid wird einmal ohne Trainings-/Testdaten gerechnet. Das bekannte volle Lag-Raster 0–511 ist damit wie in D0-L/D1-L definiert; keine auf Seen-Offsets trainierte Decoder-Tabelle. Die Regel λ=0,001·trace(G)/16 ist identisch, aber die absoluten λ-Werte unterscheiden sich bei anderer Basis-Skalierung. L16-L-Setup und Solve FP64, State-Update und Read FP32; bei exakter ZOH-Discretization und Normierung der oben definierten Basis ergab der Vorabcheck spectral radius(A_d)≈0,9874, cond(G_L)≈114,7 und cond(G_L+λI)≈105,1. Das ist erheblich besser konditioniert als D0-L und auch die beiden D1-L-Basen. Numerische Referenz, kein Performancebenchmark. Die tatsächlich ausgerollte FP32-Rekurrenz zusätzlich auf Stabilität und Impulsantwort-Parität prüfen.

**State und Payload (byte-gematcht, nicht ungeprüft parametergematcht):** S_L hat [batch,16 Basis-Koeffizienten,16 reelle Payload-Kanäle], also 16×16×4=1024 dynamische Bytes je Block. Für den Standard-LDN wird derselbe 16-dimensionale payload auf alle Basis-Koeffizienten geschrieben, nicht unabhängig pro Basis-Modus; sonst wäre die oben berechnete Impulsbasis nicht der LMU-Read. Gemeinsamer direkter Key-/Value-/Query-Feature-Zugang, dieselbe tanh-Bindungsart, rank-32-Faktoren U_k1/U_v1 wie bisher, aber U_k2/U_v2 mit output_dim=16 statt 256. Damit hat L16-L weniger trainierbare Parameter im Write/Key-Pfad (Differenz bei Rang32: 2×32×(256−16)=15.360 je Block, sofern biasfreie Faktoren). Der Read bleibt 256→32→d_model, W_gate mit 259→16 wie D0-L/D1-L, alle übrigen lokalen Backbone-/FFN-/Kopfparameter gematcht. Parameterzählung und natürliche Trainings-/FLOP-Unterschiede offen ausweisen; L16-L ist unter gleichem dynamischen Speicherbudget praktisch konkurrenzfähig zu prüfen, kein isolierter Basiswechsel im selben Netz. Eine zweckmäßige parametergematchte Zusatzkontrolle ist erst in einem präregistrierten Folgelauf zulässig, nicht nachträgliche Aufrüstung eines Gewinners.

```python
# Write input / key and value factors as in 2.4, but dimension 16.
a = tanh(U_k2_16(U_k1(rmsnorm_fixed(k_f))))
b = tanh(U_v2_16(U_v1(rmsnorm_fixed(v_f))))
u = write_allowed[:,None] * (a*b)/sqrt(16) # ||u|| <= 1
# One update per valid event, including QUERY/FILLER decay. No write there.
state = A_d_fp32 @ state_prev + b_d_fp32[None,:,None]*u[:,None,:]
# A_d broadcasts over batch, state shape [batch,16,16].
# Skip on padding, reset independent sequences to zero.
c = ridge_lag_weights(B_L, public_lag)  # real, RMS=1, same rule as 2.4a
a_q = tanh(U_k2_16(U_k1(rmsnorm_fixed(q_f))))
aligned = state * c.float()[...,None]
matched = aligned * a_q[:,None,:]
gate = softmax(W_gate(concat(rmsnorm_fixed(q_f), ell, dim=-1)), dim=-1)
read = W_read_b(W_read_a(flatten(gate[...,None]*matched)))
# Query-only Read-Mask, shared residual and FFN path.
```

Der tatsächliche skalare Referenzread bei uniformem Gate und einem identischen unit-input u ist h_Δ(d) = c_norm(Δ)^T B_L[:,d]/16. Analog zur 2.4a-Diagnose verwenden alle Filter die gleiche RMS-Normierung der Read-Gewichte; Gains sind aufgrund unterschiedlicher Payload- und Inputbasis-Skalierung **nicht** direkt als End-to-End-Amplituden vergleichbar. Die feste Normierung von b_d dient der gematchten Write-Normobergrenze ||b_du^T||_F≤1, keine nachträgliche SNR-Optimierung. Die Shared-Input-Konstruktion hat 16 statt 256 unabhängige Write-Koordinaten und gekoppelte State-Mischung; eine dichtere Rekurrenz kostet pro gültigem Schritt 16×16×16 Multiplikate/Block statt einer diagonalen Aktualisierung. Fixed Ad/bd (FP32 ca. 1088 B), Ridge-Faktor, eventuelle gesamte Offset-Tabelle und temporäre Tensoren gehören zum Modellspeicher, nicht zum persistenten Kontext; Latenz, Preflight und FLOPs getrennt messen. Kein stiller Verzicht auf L16-L bei positiver D1-L-Accuracy.

**Mathematische Grenze des Vergleichs:** Ein reelles LDN kann komplex konjugierte Eigenwerte besitzen; D1 ist ohnehin als reelle 2×2-Blöcke implementiert. Die Kontrollfrage lautet nicht, ob komplexe Zahlen realen Zahlen überlegen sind, sondern wie gut eine diagonal rotierende Exponentialbasis als Zeitgedächtnis gegenüber einer nichtrotierenden Exponentialbasis und einem etablierten reellen gekoppelten State unter einem gemeinsamen Rekonstruktionsprinzip und State-Budget funktioniert. Die Cross-Candidate-Werte aus 2.4a sprechen für L16-L in der skalaren Basisdiagnose, keine garantierte Model-Accuracy, kein automatisches Überlegenheitsurteil.

### 2.4c Präregistrierte Abstandskurve und Auflösungsprior (v0.9, Interpretation v0.10)

Die bisherige 32er-Kandidatendistanz liegt ungefähr bei der zeitlichen Auflösung T/order=512/16=32 der Legendre-Kontrolle. Dies ist eine heuristische Größenskala, keine mathematische scharfe Grenzfrequenz für das diskretisierte LDN. Die statt eines idealen Legendre-Polynoms tatsächlich verwendete Rekurrenz aus 2.4b hat eine breite Hauptkeule; bei Δ=176 liegt ihr maximaler Betragsresponse bei Lag 175. D1-L hat schmalere zentrale Keulen, aber nichtmonotone Alias-Nebenkeulen. Daher muss H-T-Leg abstandsabhängig interpretiert werden.

**Fixierter FP64-Check (17.12.2026, selbst in NumPy/SciPy reproduziert, keine Modellmessung):** Verwende dieselben B-Matrizen, P1/P2, λ, RMS-Norm und h wie 2.4a/2.4b. Distanzen s∈{4,8,16,24,32,48,64}; Ziel-Lags Δ∈{128,129,…,224} (alle 97 Integer, nicht nur sieben Query-Offsets). Aus allen 194 geordneten Paaren (Δ,Δ±s) je s (beide Seiten gleich gewichtet) berechne den Median des Betragsquotienten |h_Δ(Δ±s)|/|h_Δ(Δ)|. Keine Learned Gates oder Write-Norm-Änderungen. Archivierung zusätzlich für s=1…64 (nicht nur ausgewählte Tabellenpunkte), per Δ, Seite und Filter; Median, Maximum, Quantile und Zielgain. Die 32er-Spalte hat andere Aggregation als CC_med der tatsächlichen Seen-/Hold-out-Sets aus 2.4a; deshalb sind z.B. 0,172 und 0,151 bei L16-L kein Widerspruch.

| Filter | s=4 | s=8 | s=16 | s=24 | s=32 | s=48 | s=64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| D0-L | 0,999 | 0,998 | 0,991 | 0,979 | 0,961 | 0,887 | 0,801 |
| L16-L | 0,981 | 0,928 | 0,735 | 0,460 | **0,172** | 0,188 | 0,153 |
| D1-L P1 | 0,690 | 0,782 | 0,416 | 0,298 | 0,436 | **0,173** | 0,238 |
| D1-L P2 | 0,765 | 0,785 | 0,593 | 0,532 | 0,517 | 0,311 | 0,370 |

Kleinere Werte = geringere relative Antwort eines einzelnen gleich starken, anderszeitigen Writes. Bei 4/8/16 trennen beide rotierenden Basen besser; bei 24 nur P1 (P2 liegt mit 0,532 über L16-L 0,460). Bei 32/64 führt L16-L gegenüber beiden; bei 48 liegt P1 wieder knapp vorn. P1 und P2 sind eigene Faktorstufen, keine monotone Rangfolge oder universelle Crossover-Grenze. Zielgain, SNR, gelernte Kanalfaktoren und mehrere konkurrierende Beiträge bleiben zu messen. Die Nennauflösung von 32 Schritten erklärt die Grid-Abhängigkeit, ersetzt aber nicht die Impulsberechnung.

Reproduktionskern nach Konstruktion der vier B-Matrizen in 2.4a/2.4b (FP64/complex128):

```python
targets = np.arange(128, 225)
for basis_name, B in bases.items():
    G = B @ B.conj().T
    lam = 1e-3 * np.trace(G).real / 16
    C = np.linalg.solve(G + lam*np.eye(16), B)  # jede Spalte c(Delta)
    C /= np.sqrt(np.mean(np.abs(C)**2, axis=0, keepdims=True))
    h = C.conj().T @ B / 16
    for s in range(1, 65):
        gain = np.abs(h[targets, targets])
        ratios = np.concatenate([
            np.abs(h[targets, targets-s]) / gain,
            np.abs(h[targets, targets+s]) / gain])
        save(basis_name, s, ratios, gain)  # alle Paare, mit Delta und Seite
```

**Präregistrierte empirische Konsequenz:** Der bisherige Haupttest AT2 bleibt unverändert (primär D1-L vs. D0-L, nicht Legendre). H-T-Leg prüft zusätzlich die Abstandsabhängigkeit auf eingefrorenen Checkpoints (AT-Spacing in 4.2b) und den nächsten zufälligen Write ab N=4. Erwartet wird deskriptiv eine relativ stärkere D1-L-Selektion gegen L16-L bei engen Kandidaten; das ist keine garantierte Accuracy-Rangfolge, insbesondere bei niedrigem Gain. AT-Spacing ist ein Resolutionstest, kein zusätzlicher Interpolationstest: die formale Disjunktheit der exakten Abfrage-Lags impliziert wegen der kontinuierlichen Offset-Features keine relevante Feature-Distributionstrennung (siehe 4.2b). Für AT-Spacing zusätzlich die exakten Kandidatenpaare des neuen Manifests algebraisch auswerten (nicht nur die obigen aggregierten Mediane). Keine Auswahl neuer Frequenzraster, Decoder, Checkpoints, Abstände oder Vorhersagerichtungen aufgrund der späteren Test-Accuracy.

**Exakte Vorhersage für AT-Spacing (Anker 177, beide Seiten und beide Abfragerichtungen, vier geordnete Paare je s gleich gewichtet, Median / Maximum):**

| Filter | s=8 | s=16 | s=32 |
|---|---:|---:|---:|
| D0-L | 0,997 / 1,009 | 0,988 / 1,013 | 0,955 / 0,997 |
| L16-L | 0,925 / 0,947 | 0,725 / 0,756 | 0,180 / 0,214 |
| D1-L P1 | 0,781 / 0,787 | 0,420 / 0,428 | 0,427 / 0,460 |
| D1-L P2 | 0,786 / 0,805 | 0,602 / 0,640 | 0,508 / 0,581 |

Berechnet aus denselben FP64-Filtermatrizen. Die engere/sehr weite Rangfolge reproduziert sich damit auch für die konkreten neuen Abfragepaare. Für Empirie zusätzlich die Selektion zwischen beiden Values und die Normen messen; die absolute Accuracy ergibt sich nicht aus diesen Zahlen.

### 2.5 Matrix-State M0 und M0-d als verbindliche Bindungs- und Zerfallskontrollen

M0 und M0-d verwenden denselben Backbone, lokale Attention, Feature-Schnittstelle (Abschnitt 2.4), Write-Masken und Query-Loss wie A0/D0/D1. In jedem Block wird anstelle des spektralen Vektors eine reelle Matrix mit Shape [B,16,16] gespeichert.

```text
A0/D0/D1/D0-L/D1-L: 16 * 8 * 2 = 256 reelle FP32-Werte = 1024 Bytes/Block
M0/M0-d/L16-L:      16 * 16    = 256 reelle FP32-Werte = 1024 Bytes/Block
```

Die State-Zeile j der Matrix entspricht einer Gruppe von 16 reellen Koordinaten des Vektor-Modus j. Damit kann M0-d denselben Zerfallsfaktor a[j] für alle 16 Koordinaten dieser Gruppe verwenden.

```python
# Derselbe Feature-Zugang k_f/v_f/q_f wie bei A0/D0/D1
k = l2_normalize(W_key(rmsnorm_fixed(k_f)), eps=1e-6)  # [B,16]
v = tanh(W_value(rmsnorm_fixed(v_f)))/sqrt(16)        # [B,16]
q = l2_normalize(W_key(rmsnorm_fixed(q_f)), eps=1e-6)  # [B,16]

write = write_allowed[..., None, None] * (k[..., :, None] * v[..., None, :])

# M0:    a_row = ones(16), kein Forgetting
# M0-d:  a_row = exakt dasselbe a[16] wie bei A0/D0/D1,
#        Reihenfolge gemappt auf die 16 Matrixzeilen
S = a_row[..., :, None] * S_prev + write

r = (q[..., None, :] @ S).squeeze(-2)  # [B,16]
z = u + query_allowed * W_out(r)  # gleicher Read-Mask, Output auf d_model
z = z + ffn(rmsnorm(z))
```

State-Update, Zerfallskoeffizienten, innere Produkte und Akkumulation in FP32. W_key, W_value und W_out ohne Biases; W_key wird für Key und Query geteilt. Init der Projektionen analog Nullmittelwert-Normalverteilung mit std=1/sqrt(fan_in). Die Key-Norm ist ≤1 und der Value hat Norm ≤1; damit ist die Frobenius-Norm des Write ≤1, entsprechend der Normobergrenze der Vektorwrites. Kein zusätzlicher Normalisierungszustand. In A-T bleiben q und W_out wie oben definiert, der öffentlich bekannte Lag geht wie bei allen Modellen über W_off in den Backbone/FFN. M0/M0-d enthalten keine Phasendekodierung; mit TIME liefern sie zeitunabhängige bzw. gedämpfte Summen, daher in A-T keine starken Referenz-Ceilings. Der entscheidende Zeitvergleich ist D1−D0 (beide mit gleichem Gate-Offset-Zugang); eine stärkere explizit offset-gesteuerte Matrixkontrolle wäre ein separat registrierter Folgeversuch. Beim selben Seed sind **M0 und M0-d exakt gleich initialisiert**, unterscheiden sich nur in a_row. Auf Query/Filler ist der Write Null, Dämpfung in M0-d findet genau wie bei A0/D0/D1 an jeder gültigen Position statt. Bei Padding kein Zeitupdate und bei Sequenzreset State=0.

**Kontrolllogik:**

- M0 ist ein ungedämpfter Outer-Product-Speicher; M0-d ist die verbindliche gedämpfte Kontrolle mit identischem Zerfall pro 16er-Koordinatengruppe wie im Vektor-State. Beide laufen bereits im Erstscreening. M0-d−M0 isoliert den Effekt der Dämpfung innerhalb der Matrixarchitektur.
- **M0 in A-T ist bei N=2 strukturell begrenzt (v0.11, Swap-Test ohne Training):** Alle A-T-Writes tragen denselben TIME-Key, M0 hat keinen Zerfall. Bei zwei fernen Writes ist der M0-State daher dieselbe Summe zweier Outer Products, egal in welcher Reihenfolge die beiden Values geschrieben wurden. Werden die zwei unterschiedlichen Values zwischen den beiden Writes vertauscht, bei festem Δ und unverändertem lokalem Kontext, kippt das Oracle, die M0-Logits müssen im Eval aber identisch bleiben. Von jedem vertauschten Paar ist also höchstens eine Antwort richtig; bei iid Values ist die Populationsobergrenze dieser M0-Zelle 1/2+1/512 = 50,1953125 % (inklusive Ties). M0-d kann die Symmetrie über den Zerfall brechen. Den Swap-Test von der Δ-Intervention getrennt halten. G1-Fixture (FP32-Rekurrenz, nur gesehene Offsets): t=384, Δ=128, TIME-Writes an 224 und 256, k=q=e₉ (nullbasierte Zeile 9, H=256), projizierte Values +0,125·e₀ und −0,125·e₀; Update bis einschließlich Query. M0 liest in beiden Reihenfolgen 0. M0-d mit FP32 a=0,9972960352897644 liest −0,007335919, nach dem Swap +0,007335919. Vor W_out prüfen, mit entgegengesetzten unterschiedlichen Value-Labels.
- M0-d vs. D0/D1 ist der relevante Vergleich für State-Struktur bei vergleichbarem Zerfall. Er ändert weiterhin Write- und Readout-Struktur gleichzeitig und isoliert daher nicht bloß eine Schreiboperation. D0−A0 ist die stärkere Ablation für den expliziten Bindungs-Write.
- Keine zusätzlichen Key-/Value-Felder, persistente Zusatzslots, Normalisierer, Zielwerte oder idealisierte Dictionary-Speicher in M0/M0-d. Falls eine normalisierte Linear-Attention-Kontrolle ergänzt wird, Normalisierer mit in das State-Budget zählen (z. B. 16×15 + 16 = 256 FP32-Koordinaten).
- State-Datentyp, Bytes, Gesamtzahl Koordinaten, lokale KV-Speicher, Daten und Parameterzugang gematcht; Matrix-Readout und Vektor-Gate haben trotzdem unterschiedliche Freiheitsgrade. Aktive Parameter/FLOPs, tatsächliche Write-RMS, Hardwarespeicher und Laufzeit separat protokollieren.

**Crosstalk – M0 ist keine 16-Paare-Recall-Obergrenze.**

Bei ungedämpftem Outer-Product-Speicher und unabhängig zufällig verteilten normierten Keys in d=16 Dimensionen beträgt das erwartete Quadrat eines fremden Key-Skalarprodukts 1/d. Für vergleichbar große, unabhängige Value-Vektoren ergibt sich als vereinfachte Näherung:

```text
r(q=k_j) = v_j + sum_{i!=j} <k_j,k_i> * v_i
RMS(cross-talk) / signal ≈ sqrt((N-1)/16)
N=4: 0,43; N=8: 0,66; N=16: 0,97; N=32: 1,39
```

Die Annahmen sind für erlernte Keys/Values nicht zwangsläufig erfüllt. Dämpfung und Position verändern zusätzlich Signal und Störung. Die Rechnung ist keine Accuracy-Prognose, erklärt aber, warum M0 schon bei 16 Paaren substanzielle Interferenz entwickeln kann. Ein besseres M0 bedeutet nicht „Binding gelöst“, ein schlechtes M0 widerlegt nicht die Binding-Hypothese. Globale Attention T0 und das exakte Dictionary-Oracle behalten die Rolle der Machbarkeits-/Datenkontrollen.

Zusätzlich zur Kapazitätskurve erfassen:

- Key-Gram-Matrix auf festen unabhängigen Beispielen: mittlerer/RMS absoluter Off-Diagonalwert, Rang-/Spektren-Diagnostik; Key-, Value- und State-Normen.
- Für M0/M0-d im Offline-Test das bekannte vorab gespeicherte Sollsignal und die Summe der fremden Beiträge im Readout rekonstruieren; RMS-Crosstalk/Signalratio pro Paarzahl und Lag. Bei M0-d Matrix-Write-Beitrag entsprechend den tatsächlich angewendeten Zeilenzerfällen bis zum Query fortentwickeln. Diese Offline-Messung liefert niemals Informationen zurück ins Modell.
- Einen analytischen Sanity-Test mit orthogonalen Basis-Keys (N≤16, a=1) und unabhängigen Values ausführen: richtige Zuordnungen müssen vor dem trainierten LM-Head exakt zurückkommen. Danach zufällige nichtorthogonale Keys mit rechnerischer Cross-Talk-Näherung prüfen. Daraus keine Aussage über erlernte Queries oder Sprachmodellqualität ableiten.

M1 (Matrix mit spektraler Dynamik) ist eine spätere Ablation: ein kontrollierter M0-d-Zustand gegen denselben Zustand mit gepaarten Rotationen. Rotation über Key-/Value-Achsen kann lagabhängig die Abrufbarkeit beeinträchtigen; ein Vorteil ist nicht vorausgesetzt. Kein M1-Training im initialen Pilot.

### 2.6 Mehrfache latente Iterationen sind zurückgestellt

Das Design aus v0.1 schrieb pro Token und Block einmal und las innerhalb dieses Blocks mehrfach. Ein anderer K-Wert in einem frühen Block kann jedoch den Eingang u und damit den Write eines nachfolgenden Blocks verändern. Die Garantie einmaligen Schreibens gilt nur **pro Block und Zeitschritt**, nicht als Invarianz sämtlicher Writes gegenüber K über den ganzen Stack.

Spätere H3-Architekturen müssen entweder einen klar abgegrenzten Rechenkern auf einem eingefrorenen Memory-Snapshot wiederholen oder diese Abhängigkeit explizit modellieren und testen. K>1, Halting und latente Iterationen sind im Pilot nicht implementiert.

---

## 3. Kontrollmodelle und feste Startkonfiguration

### 3.1 Vergleichsmatrix in verbindlicher Reihenfolge

| ID | Variante | Entscheidung |
|---|---|---|
| T0 | Transformer, globale GQA | Prüft, ob die Aufgabe prinzipiell lernbar ist. |
| T1 | Identischer Transformer, W=32 | Negativkontrolle für Fern-Retrieval, Positivkontrolle für Nah-Retrieval. |
| A0 | Lokale Attention + reeller State mit separablem additivem Write, theta=0 | Pflichtkontrolle für explizites Binding. |
| D0 | Wie A0, aber fest definierter multiplikativer Write, theta=0 | Kontrollmodell für H2 und H-Bind. |
| D1 | D0 + feste phasenrotierende Modi, identischer multiplikativer Write | Erste spektrale Testvariante. |
| D0-L | D0 mit gemeinsamem Ridge-Lag-Read (θ=0, 2.4a) | Pflicht: reelle Referenz in A-T. |
| D1-L | D1 mit demselben komplexen Ridge-Lag-Read, P1 und P2 separat | Pflicht: Hauptkandidat in A-T, zwei Konfigurationen. |
| L16-L | Ordnung-16 Legendre/LMU (reelle gekoppelte Rekurrenz), ZOH, 16 Payload-Kanäle, gemeinsame Ridge-Regel | Verpflichtende starke Zeitkontrolle schon im Screening, 1024 B/Block; nicht derselbe Write-Encoder. |
| D1-T-phase | D1 mit v0.6-Plain-Phase-Alignment | Optionale Decoderablation, nicht im Pflichtscreening. |
| M0 | Lokale Attention + 16×16 Outer-Product-State, FP32, ohne Zerfall | Pflichtkontrolle, keine Recall-Obergrenze. |
| M0-d | Exakt M0 mit gleichem Zerfallsraster auf 16 Matrixzeilen wie D0/D1 | Pflichtkontrolle gegen Decay-Konfoundierung. |
| D1-U | D1 ohne aktives Mode-Gating (uniforme Gewichte), matched Unbinding und ggf. Alignment bleiben | H2a: isoliert Mode-Gating. |
| D1-T-noalign | D1 in A-T ohne analytischen Lag-Read, sonst identisch | Nach Screening: trennt Ridge/Phase-Read von Rotation ohne Alignment. |
| D0-I | Nichtrotierende, ungekoppelte reelle Zerfallsmodi | Schließt Vorteil durch ungünstige D0-Zerfallskopplung aus. |
| LRU | Parametergematchte LRU-artige Kontrolle mit komplexen diagonalen Zuständen und linearem Readout | Vor einer Neuheitsbehauptung zwingend. |

T0/T1/A0/D0/D1/M0/M0-d bilden verbindlich das Screening in A-K; A-T umfasst T0/T1/A0/D0/D0-L/D1-L/L16-L/M0/M0-d (neun Modellfamilien, **zehn Trainingskonfigurationen** wegen D1-L-P1/P2). D1 ohne Ridge wird im Zeitarm nur als mathematische Phase-only-Referenz oder später separat trainierte Ablation geprüft. D1-U, D0-I und LRU folgen bei einem belastbaren oder unklaren Phasensignal. D0/D1 verwenden bereits einen genau definierten multiplikativen Write; A0 prüft fehlende Binding-Interaktion, M0-d kontrolliert den Zerfall. Falls D0/D1 beide am Boden liegen und M0/M0-d besser funktionieren, zunächst Readout- und Cross-Talk-/Binding-Diagnostik bzw. einen gesonderten neuen Kontrollversuch prüfen, bevor weitere Phasenexperimente freigegeben werden. Falls D1 unterliegt, aber D0 klar besser als T1 ist, kann das Readout separat weiter untersucht werden; ein Phasenvorteil ist dann nicht gestützt. Keine Schlussfolgerung aus ungematchten Ressourcen.

L16-L als LMU-/Legendre-Kontrolle läuft schon jetzt (2.4b). Vor Sprachtraining bzw. publikationsrelevanter Neuheitsbehauptung zum Zeitarm: weitere state-bytematched HiPPO-LegT und FouT/S4 mit explizitem Lag-Read nach 1.2. Darüber hinaus: Griffin oder Mamba-3 als nahe Hybrid-/Phasenbaseline und Gated DeltaNet als starker Overwrite-/Retrieval-Vergleich. RetNet optional für Aussagen über gedämpftes KV-Retrieval. Mamba-2/Gated DeltaNet allein sind keine ausreichenden Phasenkontrollen [5–9]. Eine LRU-artige Reimplementierung muss als solche gekennzeichnet und darf nicht als vollständiges reproduziertes LRU-Paper ausgegeben werden.

### 3.2 Toy-Konfiguration

| Parameter | Startwert |
|---|---:|
| Modellbreite d_model | 256 |
| Blöcke | 2 |
| Attention-Heads / KV-Heads | 4 / 2 |
| Head-Dimension | 64 |
| SwiGLU Hidden-Dimension | 768 |
| Key-Vokabular | 4096 |
| Value-Klassen | 256 |
| Typen | WRITE / QUERY / FILLER (A-T: QUERY_OFFSET mit TIME; B zusätzlich Markertokens) |
| State-Modi M / Kanäle C | 16 / 8 (D0/D1) |
| Matrix-State M0/M0-d | 16 × 16, FP32, 1024 B pro Block |
| Legendre-State L16-L (A-T) | 16 Basis-Koeffizienten × 16 Payload-Kanäle, FP32, 1024 B pro Block, ZOH-Fenster 512 |
| A0 / D0 / D1 Write | separabel additiv / multiplikativ / identisch multiplikativ gemäß 2.4 |
| M0 / M0-d Zerfall | a=1 / a_row identisch zu den Vektor-Modi |
| Rang Read/Write | 32 |
| Lokales Fenster W | 32 inkl. Selbstposition |
| State / Zerfall / Rotation | FP32 |
| K | 1 |
| Trainingslänge | 512 Positionen |
| Testlängen | 512 (H1/H2 primär, In-Distribution); 2048/8192 (separat E1) |
| Smoke | Seed 11, erste 1 Mio. Positionen als Zwischenmessung, keine Architekturentscheidung |
| Screening | Seed 11, 4 Mio. Positionen je Variante **und Aufgabenarm**; je Arm gemeinsames Step-up bis 10 Mio. |
| Abschließende Kandidatenvergleiche | Seeds 11, 23, 47 |
| Effektives Batchbudget | 4096 Positionen (8 × 512) |
| Optimizer | AdamW, initial LR 3e-4, weight_decay 0,1 |
| Precision | zunächst FP32-Referenz, BF16-Modellaktivierungen nur nach Parität |

Alle Varianten teilen Datenreihenfolge, Embedding-/Kopfdefinition, Query-Positionen, Loss-Masken und Seed-Set. T0/T1 sind exakt parametergleich; A0/D0/D1/D0-L/D1-L sind exakt parametergleich (L-Varianten zusätzliche feste Konstanten, keine zusätzlichen trainierbaren Parameter); M0/M0-d sind exakt parametergleich. A0/D0/D1/D0-L/D1-L/L16-L/M0/M0-d sind exakt state-bytematched (1024 Bytes je Block); die Matrix- und Vektorprojektionen, Parameter und FLOPs unterscheiden sich. Zwischen Transformer und Hybrid sowohl die natürlichen Parameterzahlen als auch bei Bedarf einen auf ±5 % angeglichenen Parametervergleich (z. B. FFN-Breite) berichten. Separat auf gleichem Positionsbudget, aktivem Parameterbudget, gemessenen FLOPs und Laufzeit vergleichen. Eine dieser Angleichungen ersetzt keine andere.

Vorgeschlagene Config (muss implementiert werden):

```yaml
experiment: slrn_toy_v011
stage: A
task: A-K # zweiter separater Run: A-T
variant: D1
seed: 11
model:
  d_model: 256
  n_blocks: 2
  heads: 4
  kv_heads: 2
  ffn_dim: 768
  rope: true
memory:
  window: 32
  modes: 16
  complex_channels_per_mode: 8
  projection_rank: 32
  decay: fixed_logspaced
  half_life_range: [4, 4096]
  phase: fixed_logspaced_permuted  # D0/D0-L/A0: zero
  period_range: [4, 4096]
  frequency_permutation_seed: 314159
  readout: tied_key_hadamard_then_query_gated
  public_lag_alignment: false # A-T: true, A0/D0 theta=0
  offset_feature_dim: 3
  lag_decoder: none # A-T D0-L/D1-L/L16-L: shared_ridge_rule
  legendre_order: 16 # L16-L only
  legendre_window: 512
  legendre_payload_channels: 16
  legendre_discretization: zoh
  legendre_normalize_impulse: true
  lag_ridge_trace_fraction: 0.001
  lag_grid: [0, 511]
  lag_weight_norm: rms_abs_one
  permutation_algorithm: numpy_default_rng_PCG64
  time_phase_permutation_seeds: [314159, 271828]
  state_dtype: float32
  write_dtype: float32
  iterations: 1
  matrix_state_shape: [16, 16]   # M0, statt Vektorstate
  vector_write: multiplicative_tanh_product   # A0: separable_additive
  vector_write_max_norm: 1.0
  feature_interface_A: direct_shared_key_value
  feature_interface_B: post_local_context
  matrix_decay: none      # M0-d: matched_mode_rows
  key_normalize_eps: 1.0e-6
data:
  sequence_length: 512
  key_vocab: 4096
  value_classes: 256
  queries_per_sequence_max: 8    # A-K: min(8, n_pairs); A-T: genau 1
  time_key: reserved_TIME
  time_primary_offsets: [128, 160, 192, 224] # train/val/seen
  time_heldout_offsets: [144, 176, 208] # test only, same context
  time_primary_write_counts: [2, 4] # N8/16+ secondary stress, all sweep points trained
  time_near_offsets: [8, 16, 24, 31]
  time_query_position_range: [384, 511]
  pair_counts: [1, 2, 4, 8, 16, 32, 64, 128]
  primary_lag_bin: [128, 255]
  answer_loss_only: true
  answer_tokens_in_input: false
train:
  effective_batch_positions: 4096
  total_positions: 4001792       # v0.11: 977 volle Updates (Screening)
  smoke_checkpoint_positions: 1003520 # v0.11: Log-Schwelle nach vollem Update 245, kein geteilter Batch
  escalation_limit_positions: 10002432 # v0.11: 2442 volle Updates
  optimizer: adamw
  peak_lr: 0.0003
  weight_decay: 0.1
  grad_clip: 1.0
  warmup_fraction: 0.05       # v0.11: von escalation_limit_positions (10M) = 122 Updates
  lr_schedule: warmup_then_constant # v0.11: kein Decay; 4M = Präfix von 10M
```

Ein Mio. Positionen bei 4096 Positionen pro effektivem Batch sind nur rund 244 Updates, die sich auf acht Paarzahlen und mehrere Lag-Bins verteilen. 1M ist ausschließlich Smoke-/Lernkurven-Checkpoint. Das Screening ist von Anfang an mit 4M Positionen pro Variante (rund 977 Updates) geplant; bei unzureichend gelernter Referenz gemeinsam bis 10M (rund 2442 Updates) erhöhen. A-T hat bei 4M Positionen nur 7816 Trainingssequenzen und damit 7816 Query-Ziele (977 volle Updates), bei 10M 19536 (2442 Updates). Das ist trotz erweitertem Screening ein schwaches Signal und kein Grund zur Verwerfung bei fehlender T0-/T1-Lernbarkeit. Verteile Trainingssequenzen über jede Paarzahl und Lag-Gruppe stratifiziert; tatsächliche Sequenz-, Query- und Update-Budgets je Bin loggen. Keine Architektur anhand eines untertrainierten 1M-Checkpoints verwerfen.

---

## 4. Daten und Testmatrix

### 4.1 Generierung und Loss (A-K, B; A-T siehe 4.2b)

- Pro Sequenz zufällige eindeutige Keys ohne Zurücklegen wählen. Values unabhängig gleichverteilt aus 256 Klassen ziehen. Filler sind unabhängig von der Zuordnung.
- Randomisierte Reihenfolge der WRITE-/QUERY-/FILLER-Ereignisse; Query-Keys bevorzugt aus bereits geschriebenen Keys und vorab festgelegten Abstands-Bins ziehen. Für B gelten feste dreiteilige Writes und zweigeteilte Queries ohne Zielsymbol.
- Pro Sequenz min(8, Anzahl Paarbindungen) Queries auf verschiedene bereits geschriebene Keys. Bei ein oder zwei Paaren sind es entsprechend ein oder zwei Queries; nicht mit identischen Wiederholungen die nominelle Stichprobe aufblasen. Stratifiziere den Trainingsgenerator nach Paarzahl und Nah-/Fern-Bin. Alle Queries betreffen bereits gültige Writes. Antworten werden **niemals** in die Eingabesequenz eingefügt, auch nicht bei früheren Queries. Das verhindert Kopier- oder Antwortlecks.
- Die Zielzuordnung ist für jedes Beispiel neu. Kein Wörterbuch, keine global fixierte Zuordnung, kein deterministischer Zusammenhang zwischen Key-ID und Value-ID.
- Cross-Entropy nur an Query-Ausgaben; aggregiere zunächst pro Sequenz über deren gültige Queries und dann pro Batch über Sequenzen (alternativ explizit kapazitätsbalancierte Gewichtung). Damit dominiert ein Acht-Query-Beispiel den Ein-Query-Bin nicht automatisch. Gleiche Loss-Normalisierung für alle Modelle. Für Evaluation Accuracy pro Paarzahl und Query ausweisen. Zufallsbaseline 1/256 = 0,390625 %. Exact Match pro Query.
- Für jede Variante identische Generator-Seeds und identische Beispiele beim Vergleich. Train-, Validation- und Test-Generatoren erhalten disjunkte RNG-Streams; Testmanifeste bleiben unverändert.
- Protokolliere tatsächliche statt nur gewünschte Zahl Writes, Queries und Distanz pro Fall. Fälle mit nicht erfüllbarem Ziel-Bin neu generieren, niemals zur Verfälschung der Statistik in einen anderen Bin verschieben.
- **Last pro Query (v0.11):** Die nominelle Paarzahl N ist eine Sequenzeigenschaft; eine Query sieht nur die vor ihr geschriebenen Bindungen. Beispiel: Writes an 0–7, Queries für diese Keys an 128–135 und acht weitere Writes entweder an 8–15 oder an 400–407 erfüllen beide N=16 und Lag 128, die Queries sehen aber 16 bzw. 8 Bindungen. Für jede gewertete Query die Zahl unterschiedlicher vorher geschriebener Keys (`load_at_query`) und die Zahl der Writes zwischen Ziel-Write und Query protokollieren. Primärmetriken in A1, A1-H1, A2-H2-K sowie K90/K50 verwenden die **Volllast**-Definition: In den Eval-Manifesten dieser Zellen liegen alle N Writes vor der ersten gewerteten Query, jede gewertete Query sieht also Last N. Kurven über nominelles N bei verschachtelten Sequenzen werden nur sekundär als *Sequenzlast-Kurve* berichtet. Das Training darf verschachtelt bleiben; nicht erfüllbare Volllast-Zellen als N/A kennzeichnen.

### 4.2 Kapazitätskurve als experimenteller Kern (A-K, A1/A2)

**Paarzahlen:** 1, 2, 4, 8, 16, 32, 64, 128. Alle sieben Pilotmodelle auf derselben Matrix aus Paarzahl und Lag auswerten. Die Kapazitätskurve ersetzt den alleinigen 64-Paare-Haupttest, der sehr wahrscheinlich an einem Bodeneffekt scheitern könnte.

Trainiere A mit gemischten Paarzahlen bei Länge 512, Nah- und Fern-Lags (Trainingsverteilung bei allen Varianten gleich). Hauptevaluation ebenfalls Länge 512; keine unbekannten Lags in H1/H2.

| Testgruppe | Kontext | Paarzahl | Query-Lag | Zweck |
|---|---:|---|---|---|
| A-Nah | 512 | Sweep 1–128 | 1–31 | T1-Positivkontrolle und Nah-Retrieval |
| A1 | 512 | Sweep 1–128 | 128–255 | Haupt-Kapazitätskurve |
| A1-H1 | 512 | 16 | 128–255 | Vorab fixierter H1-Vergleich (D1−T0) |
| A2-H2-K | 512 | 4 und 16 | 128–255 | Vorab fixierter H2-K-Vergleich (D1−D0), Lag unbekannt |
| A-Grenztest | 512 | 4 und 16 | 32–62 / 63–127 | Übergang am Ende des lokalen Pfads |
| B | 512 | Sweep 1–128 | 128–255 | Später: rohes, erlerntes Binding |

Bei B belegt ein Write drei Positionen und ein Query zwei. Wenn eine Kombination aus Paarzahl, Abstands-Bin und Queryzahl nicht erzeugbar ist, markiere sie explizit als N/A, ohne sie durch einen anderen Bin zu substituieren. Genau dieselben Fälle für alle Modelle.

**Kapazitätsmetriken (pro Modell, Seed und Lag-Bin):**

- Query-Exact-Match (%) für jeden Punkt bei 1/2/4/8/16/32/64/128 Paaren; Streuung und gepaarte CIs.
- K90 = größte getestete Paarzahl, bis zu der alle kleineren getesteten Punkte sowie dieser Punkt mindestens 90 % Accuracy erreichen. Keine Interpolation. Wenn bereits 1 Paar verfehlt: K90 <1; wenn alle bestehen: K90 ≥128 (rechtszensiert). Zusätzlich Unsicherheit pro K90 aus Sequenz-Bootstraps und Seed-Streuung berichten.
- K50 analog zur Beschreibung des Kurvenabfalls, als sekundäre Kennzahl.
- Gleich gewichteter Mean-Accuracy-Score über alle **vorab gültigen** Sweep-Punkte als deskriptive Gesamtsicht; nicht als Ersatz für die Haupttests verwenden. Paarezahl vs. Exact Match mit Fehlerbalken für T0/T1/A0/D0/D1/M0/M0-d plotten. Keine Kurve aus hypothetischen Werten.

H2-K und H2-T werden getrennt und nicht anhand des zufällig besten Kurvenpunkts entschieden. In A-K ist primär die gleich gewichtete Differenz (D1−D0 bei N=4 plus D1−D0 bei N=16) / 2; im Zeitarm D1-L−D0-L bei N=2/4 und mit gleich gewichteten P1/P2 je Offset-Split. Beide Einzelwerte und die vollständige Kurve ausweisen. Niedrige und mittlere Lasten testen, bevor hohe Kapazität geprüft wird.

**Boden-/Deckeneffekt (je Arm):** Zufallsniveau ist 0,39 %. Wenn D0 und D1 in beiden vorab festgelegten Zellen auf ≤10 % Accuracy fallen, besteht ein Binding-/Kapazitätsbottleneck; H2 ist unentschieden. Liegen beide in beiden Zellen ≥97 %, ist der primäre Effekt durch Deckeneffekt unentscheidbar. Grenzwertprüfung ist eine vorab definierte Diagnostik, keine nachträgliche Auswahl günstiger Bins. Wenn nur eine Zelle uninformativ ist, beide weiterhin gleich gewichten und abweichende Kapazitätskurve transparent berichten. Neue Confirmatory-Tests mit eigenem Manifest/Entscheid statt rückwirkender Verschiebung von H2.

### 4.2a Separate Längenextrapolation (A3/A4/A5)

Der Primärtest der Gedächtnisarchitektur liegt bei gelernten Längen und Lags. Längenextrapolation ist eine **eigene** Forschungsfrage E1, weil beispielsweise auch T0 bei längeren RoPE-Kontexten versagen kann. Eingefrorene, bei Länge 512 trainierte Checkpoints verwenden; keine Anpassung von RoPE, Frequenzen, State-Decay, Halting oder Gewichten anhand des Tests.

| Test | Training | Evaluation | Paarzahl/Lag | Aussage |
|---|---:|---:|---|---|
| A3-L | 512 | 2048 | 16 Paare, Lag 128–255 | Längere Sequenz, bekannter Query-Abstand |
| A3-D | 512 | 2048 | 16 Paare, Lag 512–1023 | Unbekannter Query-Abstand bei gleicher Last |
| A4-L | 512 | 8192 | 16 Paare, Lag 128–255 | Stress: Länge bei bekanntem Abstand |
| A4-D | 512 | 8192 | 16 Paare, Lag 2048–4095 | Stress: Länge und Reichweite |
| A5 (optional) | 2048 | 2048 | 16 Paare, Lag 512–1023 | Separates längeres In-Distribution-Training, falls A3-D nicht interpretierbar |

L = längere Sequenz bei trainiertem Lag, D = neuer Lag. Anzahl geschriebener Key-Value-Paare, Queryzahl, Werteverteilung und Aufgabenformat konstant halten. Verlängere über zusätzliche unabhängige Filler/Prefix; bei L-Tests relative Positionen der relevanten Writes/Queries erhalten und absolute Positionen gezielt nach hinten verschieben. Optional zweite Last 64 Paare als Stresstest, getrennt auswerten. T0 auf Nah-/Fern- und In-Distribution-Leistung prüfen. Wenn T0 bei OOD-Länge scheitert, E1 für T0 dokumentieren, aber **H1/H2 nicht deswegen als gescheitert oder unentschieden markieren**. A5 ist ein eigenes Trainingsregime, kein automatisch freigegebener Lauf und darf eingefrorene A3-Ergebnisse nicht ersetzen.

### 4.2b Zeitadressierte Kapazitätskurve (A-T)

- Pro Fall Kontext 512, genau eine Query; N=1/2/4/8/16/32/64/128 Write-Ereignisse **mit demselben TIME-Key**, jedes Value unabhängig gleichverteilt aus 256 Klassen. Queryposition t gleichverteilt als Integer 384–511 (0-basiert). Für eine **echte Abfrage** statt eines eindeutigen Zielkandidaten im zugelassenen Offset-Set: im gewählten Split/Bin (vier Near-/Seen-Offsets bzw. drei Held-out-Offsets) zuerst m=min(N,3) unterschiedliche Kandidatenoffsets gleichverteilt ohne Zurücklegen wählen und an allen t−d_k je einen identischen WRITE-Typ mit unabhängig gezogenem Value platzieren. Erst danach öffentlichen Δ gleichverteilt aus diesen m Kandidaten wählen. Die übrigen N−m Writes zufällig ohne Zurücklegen aus 0…t−1 ziehen, dabei alle Positionen t−d des gewählten zulässigen Offset-Sets ausschließen. Alle sonstigen Positionen sind unabhängige Filler. Kein Write nach der Query, keine Antwort-Tokens, kein Marker am Ziel-Write, keine targetabhängige Value-Verteilung. So sind alle m Kandidaten vor Query symmetrisch und der Ziel-Offset bleibt marginal gleichverteilt; bei N=2 sind zwei, bei N≥3 drei plausible Kandidaten vorhanden, sowohl Seen als auch Held-out. Die v0.6-Generierung mit nur einem erzwungenen Ziel-Write hätte besonders bei N=2/4 häufig die Auswahl ohne Nutzung des Query-Offsets erlaubt, weil zufällige Distraktoren fast nie genau auf einen zulässigen Offset fallen. Diese Anpassung ist vor Training festgelegt, A-K bleibt unverändert. Unstrukturierte zufällige Distraktoren wie v0.6 können ergänzend aus einem eigenen sekundären Manifest ausgewertet werden (ohne Wechsel des Haupttests).
- Training stratifiziert über alle acht N-Stufen, zu gleichen Anteilen Nah- und Fern-Bin, innerhalb des Bins gleichverteilt über die vier jeweiligen Offsets. Validation nutzt ausschließlich dieselben Offset-Werte; neue Werte, Write-Positionen und Sequenzen. Held-out-Abstände 144,176,208 erscheinen **nie als angefragte Offsets** in Training, Validation, Lernratensuche, Checkpointwahl oder Smoke-Test. Sie dürfen zufällig der Distanz eines nicht adressierten Distraktor-Writes entsprechen. Das ist keine Supervision für eine Query bei diesem Abstand.
- Evaluation bei unveränderten Checkpoints, gleicher Kontextlänge (512), gleicher Writezahl und Query-Positionsverteilung. Seen und Held-out werden anhand separater, vor dem Training fixierter RNG-Streams und Testmanifeste ausgewertet. Für Screening und Bestätigung zusätzlich disjunkte Test-Sequenzen/Manifeste verwenden; nach dem Screening keine Frequenzen, Decoder, Schwellen, Offset-Mengen oder Hyperparameter anhand der Held-out-Ergebnisse ändern. Bei Änderung gilt ein neuer präregistrierter Versuch mit frischen Testfällen und einem unangetasteten Offset-Split. Für jeden Split gleiche Fälle für alle zehn Trainingskonfigurationen (neun Modellfamilien, zwei D1-L-Permutationen und L16-L); innerhalb jeder N-Zelle die Offsets gleich oft bzw. bis auf Rundung gleich häufig. T0/T1, D0/D0-L/D1-L/L16-L und die übrigen Modelle erhalten die identischen öffentlichen Offsets. Alle drei analytischen Ridge-Decoder sind von vornherein für das ganze Lag-Raster definiert; keine Finetuning-/Adapter-Korrektur oder λ-Anpassung an Held-out-Fälle.
- Ziel-Oracle = Value an t−Δ. Die Lags sind relativ zum tatsächlich ausgeführten Update, inklusive Dämpfung und Rotation an der Query-Position. Padding zählt nie mit. Der Datensatz enthält Δ öffentlich als Query-Feature; das Modell darf keine Target-Position aus Testmetadaten beziehen. T0/T1 erhalten den gleichen Offset und nutzen ihn zusammen mit Positionsinformation.

| Testgruppe | Kontext | Writes | Öffentlich abgefragte Offsets Δ | Zweck |
|---|---:|---|---|---|
| AT-Nah | 512 | Sweep 1–128 | 8, 16, 24, 31 | T1-Positivkontrolle |
| AT1-seen | 512 | Sweep 1–128 | 128, 160, 192, 224 | Zeitadressierte Kapazitätskurve, trainierte Offsets |
| AT2-seen | 512 | 2 und 4 | 128, 160, 192, 224 | Primär H2-T-seen: D1-L−D0-L, P1/P2 gleich gewichtet |
| AT1-holdout | 512 | Sweep 1–128 | 144, 176, 208 | Untrainierte Offsets, keine Längenänderung |
| AT2-holdout | 512 | 2 und 4 | 144, 176, 208 | Primär H2-T-holdout: D1-L−D0-L, P1/P2 gleich gewichtet |
| AT-Leg | 512 | 2 und 4 | Seen und Held-out separat | Verpflichtend: D1-L-P1/P2 vs. L16-L, keine formale vierte/fünfte H2-Hypothese |
| AT-Spacing | 512 | 2 | Anker 177; Gegenkandidat 177±8/16/32 (exakt nicht als Query-Lags trainiert) | Sekundärer Auflösungstest, kein Interpolationsclaim; 32 als Referenzabstand; eingefrorene Checkpoints, gepaart je Abstand |
| AT-RandomNear | 512 | 4, 8, 16, 32, 64, 128 | AT1-seen und -holdout | Sekundäre Nächster-zufälliger-Write-Strata, keine neuen Trainingsfälle |
| AT-Stress | 512 | 8, 16, 32, 64, 128 | Seen und Held-out separat | Sekundär, Kapazitäts-/Floor-Diagnose |

**AT-Spacing (reiner Auflösungstest hinsichtlich seiner Fragestellung, sekundär, verpflichtende Auswertung, kein Training):** Drei Zellen s=8,16,32 mit je 1000 unabhängigen Historys pro Eval-Phase (Screening/Bestätigung disjunkt; vorab eigene RNG-Streams und Hashes). Setze N=2, t uniform 384…511. Zwei gleichberechtigte Kandidaten an t−177 und t−(177+σs), σ∈{−1,+1} gleichverteilt; Values unabhängig uniform aus 256 Klassen, keine Zielmarker, Filler/Backbone unverändert. Query-Offset uniform unter den zwei Kandidaten (balancierte σ×Zieltyp-Strata); gleiche Historys/Query-Inputs für alle zehn Varianten. Die Wahl des Ankers 177 statt 176 macht die **exakten Integer-Query-Lags** {145,161,169,177,185,193,209} disjunkt zu den trainierten Query-Lags und zum bisherigen Haupt-Held-out-Split. Das ist eine organisatorische Trennung der Abfragewerte, keine Trennung im kontinuierlichen Feature-Raum: bei 161 und 193 beträgt der Abstand zum nächsten trainierten Fernoffset nur einen Schritt; 145,177,209 liegen jeweils einen Schritt von einem bisherigen Held-out-Offset entfernt. Mit kontinuierlichen Features Δ/512 und logarithmischer Lag-Kodierung kann ein gelerntes Gate diese Punkte nahezu wie benachbarte Offsets behandeln. Wie glatt das tatsächlich gelernte Gate reagiert, bleibt empirisch zu prüfen. Alle Modelle erhalten denselben öffentlichen Offset. Diese sieben Lags nie als Query-Offset in Training, Validation, Modell-/Hyperparameterwahl oder Smoke-Tests; auch keine Nutzung zur Wahl des Haupt-Held-out-Splits. Keine neuen Modellläufe. Bei Bedarf die zweite gültige Abfrage auf derselben History nur als separate Query-Intervention auswerten, nicht als unabhängigen Fall. Abstände und Vorzeichen, Zieltyp (Anker vs. anderer), absolute Lags und Kandidatenselektion getrennt berichten. Der Anker-Teil ermöglicht den Vergleich bei festem Ziel-Lag 177; er ist nur konditional deskriptiv (Anker allein wäre ohne Query identifizierbar), die symmetrische Gesamtheit bzw. beide korrekten Abfragen prüfen echte Selektion. Andere Kandidaten-Lags variieren mit s; deshalb keine reine kausale Wirkung der Distanz auf ein gelerntes Modell aus dem Gesamtmittel ableiten. Vorab die genauen h(Δ,d)-Ratios beider Seiten und Abfragerichtungen auf diesen Paaren berechnen. Ergebnisse nicht mit AT2 poolen, keine Änderung der drei formalen H2-Effekte oder des 32er-Hauptgrids. Evaluation kostet zusätzlich 3000 Sequenzen je Variante und Eval-Seed/Phase (10 Varianten: 30.000; optionale Query-Intervention separat), keine neuen Trainingspositionen; aus Eval-Preflight budgetieren.

**AT-Spacing – Abstand zur Trainingsverteilung und modellinterner Referenzvergleich (v0.10).** Für jeden angefragten Lag, zusätzlich für den konkurrierenden Lag, wird der Abstand zum nächstgelegenen trainierten Query-Offset protokolliert: d_train(Δ)=min_{q∈Q_train}|Δ−q|, Q_train={8,16,24,31,128,160,192,224}. Der nächste trainierte Offset ist hier immer aus dem Fern-Bin. Der Abstand zum bisherigen Haupt-Held-out-Set {144,176,208} ist eine zusätzliche deskriptive Größe, kein Maß für die Trainingsdistanz.

| Query-Lag Δ | Nächster trainierter Offset | d_train (Schritte) | Abstand zum nächsten Haupt-Held-out-Offset | Spacing-Zelle |
|---:|---:|---:|---:|---|
| 145 | 160 | 15 | 1 | 32 |
| 161 | 160 | 1 | 15 | 16 |
| 169 | 160 | 9 | 7 | 8 |
| 177 | 192 | 15 | 1 | 8, 16, 32 (Anker) |
| 185 | 192 | 7 | 9 | 8 |
| 193 | 192 | 1 | 15 | 16 |
| 209 | 224 | 15 | 1 | 32 |

Die exakte Query-Lag-Disjunktheit dient der Datenhygiene. AT-Spacing wird nicht als weiterer Nachweis der Offset-Interpolation, Out-of-Distribution-Generalisierung oder Längenextrapolation gewertet; dafür bleiben AT2-holdout bzw. E1 eigenständig. Die Spacing-Zellen sind auch hinsichtlich d_train nicht identisch: insbesondere sind die Nicht-Anker-Queries in s=16 sehr nah an trainierten Offsets, anders als s=32. Berichte je Modell/Seed/Permutation/s, tatsächlichem Query-Lag, d_train und Kandidaten-Lag auch Gate-/Readout-Diagnostik; kein Pooling, das diese Unterschiede verdeckt.

**Referenz s=32:** Dieser Abstand entspricht der kleinsten erzwungenen Kandidatendistanz im trainierten Fern-Grid (dort auch 64/96 möglich), aber das 177-zentrierte Abfragegitter selbst ist verschoben und wurde nicht exakt trainiert. Nah-Training enthält andere, kürzere Abstände; 8/16 sind also primär eine Änderung der erzwungenen Kandidatenstruktur *im Fern-Bin*, nicht notwendigerweise aller jemals beobachteten Abstände. Bei s=8/16 kommt zur analytischen Basisauflösung eine Änderung dieser trainierten Fern-Kandidatenstruktur hinzu. Innerhalb jedes Modells pro Seed, über gleich gewichtete Vorzeichen×Zieltyp-Strata:
- Accuracy(s), NLL(s), Selektion und tatsächlichen Zielgain/Interferenz separat für s=8,16,32 berichten.
- Modellinterne deskriptive Kontraste ΔAcc_M(s)=Acc_M(s)−Acc_M(32) in Prozentpunkten für s=8 und 16; analog NLL/Interferenz. Negative Werte bedeuten schlechtere Accuracy als bei 32. Zusätzlich dieselben Kontraste nur im Anker-Zielstratum (Δ=177), damit Query-Offset und d_train dort gleich bleiben. Die konditionale Ankerdiagnose allein ist kein Nachweis echter Query-Nutzung; die symmetrische Gesamtheit und Query-Intervention bleiben maßgeblich.
- Gegenüber L16-L ergänzend die Differenz der modellinternen Kontraste für D1-L-P1/P2 (und D0-L als Referenz): ΔAcc_D1-L(s)−ΔAcc_L16-L(s). Positive Werte bedeuten relativ geringeren Accuracy-Verlust bzw. höheren Gewinn beim Wechsel auf engere Abstände. Gepaarte Modellfälle innerhalb jeder Zelle; die unabhängigen Historys unterschiedlicher s-Zellen nicht fälschlich als gepaarte Beobachtungen behandeln. Für deskriptive CIs unabhängiges, stratifiziertes Bootstrap je s, gleiche Resampling-IDs für alle Modelle derselben Zelle. Kein neuer formaler Hypothesentest.
- Algebraische Ratios der konkreten Paare (2.4c), Zielgain und tatsächliche Read-Interferenz den modellinternen Kontrasten gegenüberstellen. s=32 kontrolliert den trainierten Fern-*Abstand*, nicht jeden möglichen Distributionseffekt der absoluten Lags oder gelernten Gates. Die Gegenüberstellung macht die Auflösung und den zusätzlichen Shift der Kandidatenstruktur sichtbar, trennt sie aber nicht kausal vollständig: insbesondere können Query-Lag-Nähe, Lag-spezifischer Gain, konkurrierende absolute Lags und gelernte Komponenten mitwirken. Ein Unterschied trotz guter analytischer Selektion ist Anlass für Diagnose, kein automatischer Beweis eines Gate-Versagens. Keine Änderung von Primärtests, Architektur, Daten oder Evaluationsbudget.

**AT-RandomNear (sekundär, N≥4):** Nutze die bestehenden gehaltenen AT1-Fernfälle ohne Änderung. Sei d_min_random=min_{r∈R}|lag(r)−Δ| mit R ausschließlich den N−m tatsächlich zufällig gezogenen Writes (erzwungene Kandidaten einschließlich anderer plausibler Zielpositionen ausgeschlossen). Bins 1–4, 5–16, >16 Schritte; bei keinem zufälligen Write eigene Kategorie NA (N≤3; nicht in >16). Für N≥4 pro Modell, Seed, Permutation, Split, N und Bin: Fallzahl, Exact Match, Query-NLL, Anteil anderer gespeicherter Werte, gepaarte Differenz D1-L-P1/P2−L16-L und vs. D0-L mit deskriptivem CI, gemessene z_R/z*- und Zielgain-Normen, Alter/Seite des nächsten zufälligen Writes (jünger/älter, Tie separat), Δ. Abstand zum nächsten *beliebigen* Konkurrenten wie bisher zusätzlich, niemals mit d_min_random verwechseln. Stratifiziere nach N und Δ bzw. zeige pro N/Lag-Bin (bei kleinen Zellen Counts und breite Intervalle, keine scheinpräzise Rangfolge oder nachträglich optimierte Bin-Grenze). Gleiche Fälle, Paare und Resampling-IDs für alle Modelle. Keine Aggregation, die eine Lastverschiebung zwischen Bins mit einem Auflösungseffekt verwechselt; bei zu wenig Fällen für einzelne Strata vorab fixierte zusätzliche unabhängige Eval-Fälle derselben Generatorregel, nicht selektiv abhängig von Modellfehlern. Hypothese: L16-L verliert relativ bei nahen zufälligen Writes, wenn deren Interferenz gemäß Basischeck dominiert, kann dagegen bei größerem Abstand besser abschneiden; Gain-/Decoder-/Payload-Konfounder berücksichtigen. Keine formale zusätzliche H2-Entscheidung.

Held-out ist **Offset-Interpolation** innerhalb der Trainingsdistanz-Spanne, keine Längenextrapolation oder Extrapolation außerhalb der trainierten Lag-Spanne. Ein Learned Gate könnte bei vier Seen-Werten ein diskretes Schema erlernen. Die Held-out-Auswertung prüft die Generalisierung des gesamten Readouts (auch der trainierbaren Komponenten), nicht nur ob die analytische Phase berechenbar ist. D0-L, D1-L und L16-L werten beliebige Offsets innerhalb 0–511 mit derselben Ridge-Regel aus: kein künstlicher Generalisierungsbonus für die komplexe Basis allein.

Bei N=1 genügt ein einzelner Write; das ist ein Read-/Phasenkorrektur-Sanity-Check, kein Beweis zeitlicher Selektion. **Offset-Nutzungskontrolle:** Ein reiner Oracle-Rater ohne Δ, der einen der m gleich wahrscheinlichen Kandidatenwerte auswählt, hat bei unabhängigen uniformen Values erwartete Accuracy 1/m+(1−1/m)/256 (N=2: 50,20 %, m=3: 33,59 %); das ist eine informative idealisierte Baseline, nicht die tatsächliche 1/256-Klassenchance und keine Architektur. Vergleiche Recall und Anteil korrekter Kandidaten-Ausgaben getrennt mit dieser Baseline. Aus getrennten Testfällen je mindestens 1000 Paare bei N=2/4 erzeugen: exakt gleiche Writes, Queryposition und Filler, aber zwei verschiedene gültige Δ im selben Offset-Split mit unterschiedlichen Ziel-Values (Kollisionen nur in dieser Diagnose ausfiltern). Beide Antworten richtig sowie Änderung der vorhergesagten Klasse messen; diese gepaarten Kopien sind nicht unabhängige Haupttestfälle. Eine Accuracy-Differenz ohne belegte queryabhängige Selektion ist kein Nachweis eines funktionsfähigen Zeitgedächtnisses. AT2 prüft mehrere konkurrierende Writes bewusst bei N=2/4, damit ein Floor bei N=16 nicht beide Hauptzellen unbrauchbar macht. N=16 und die ganze Kapazitätskurve bleiben Pflicht in Training und Evaluation, jedoch nicht formale Hauptzelle. Berichte je Split und Offset die Accuracy, K90/K50 über Writes (nicht verschiedene Keys), Ziel-/Interferenzsignal und Normen vor/nach Ridge-Lag-Gewichtung, Cross-Candidate-Relationen der tatsächlichen Writes/Readouts sowie gain-konditionierte Normen nach 2.4a, außerdem Abstand zum nächsten konkurrierenden Write und separat d_min_random nach AT-RandomNear (vorab deskriptive Bins 1–4, 5–16, >16 Schritte, NA falls kein zufälliger Write), jüngste Distraktoren bei Lag 1–31 vs. übrige sowie Alter des Ziel-Writes; Fehlertypen (anderer gespeicherter Value vs. nicht gespeicherter Value). Berichte auch den absoluten Seen→Held-out-Abfall für jedes Modell und die Differenz dieser Abfälle D1-L−D0-L je Permutation; bei unterschiedlichen Offset-Mengen als deskriptive Generalisierung, nicht kausale Wirkung des Holdouts. Alle zehn Kurven einschließlich L16-L und T0 mit Offset als Qualitätsreferenz (D1-L-P1/P2 nicht verdeckt mitteln). Kein gemeinsamer Gesamt-Score aus A-K/A-T bzw. aus Seen/Held-out. Zeitadressierte Tests jenseits der Trainingslänge bleiben gesonderte spätere Experimente (E1 bleibt A-K).

### 4.3 Zusätzliche Diagnostik

- **Multi-Key Retrieval:** mehrere Queries aus einer Folge, Zahl gleichzeitig gespeicherter Paare variieren. A0/D0 isolieren Write-Binding; M0/M0-d vergleichen Matrixgedächtnis mit und ohne Dämpfung. Zahl unabhängiger Query-Ziele und K90 ausweisen. Key-Gram-/Cross-Talk-Diagnostik (2.5) immer ergänzen.
- **Overwrite / last-write-wins:** nach definiertem Abstand denselben Key mit neuem Value beschreiben; Frage nach dem letzten Write. Werte müssen verschieden sein, neue Zuordnung zufällig. Separate Daten-/Taskfamilie, kein Bestandteil des primären Phasenvergleichs. [11]
- **Interferenz:** füge zwischen Write und Query 0, 4, 16, 64 oder 256 weitere zufällige Writes ein, bei vergleichbarem Lag durch Ersetzen von Fillern. Zeigt, ob Fehler von zeitlichem Zerfall oder Überschreiben/Überlagerung abhängen.
- **Memory-off-Kontrolle (v0.11 ersetzt die State-Reset-Ablation):** Den State erst unmittelbar vor einer fernen Query zu löschen ist keine saubere Kontrolle: Lag eine andere Query in den letzten 31 Positionen, steckt deren Gedächtnis-Read bereits im lokalen KV von Block 2. Stattdessen die ganze Sequenz erneut ausführen, mit maskierten Gedächtnis-Reads in beiden Blöcken ab Position 0 und unveränderter lokaler Attention. Prüfen, dass eine Änderung des entfernten Ziel-Values die Logits dann nicht verändert. Ein auf Gedächtnis beruhender Vorteil muss in diesem Replay weitgehend verschwinden. A-T hat genau eine Query pro Sequenz und ist von diesem Pfad nicht betroffen. 
- **Binding-Diagnostik:** A erfolgreich, B schlecht → zuerst Parsing/lokales Binding untersuchen. A0 schlecht, D0 gut → Signal für multiplikativen Write (bei gleicher Readout-/Decay-Struktur); M0 gut, M0-d schlecht → Decay-Konfounder; beide Matrixmodelle gut, D0/D1 schlecht → State-/Readout-Struktur untersuchen. Alle komprimierten Modelle bei hoher Last schlecht → Crosstalk und Kapazitätsgrenze; nicht automatisch ein negativer H2-Befund. Alle schlecht inklusive T0 → zuerst Generator/Training prüfen.
- **Oracle-Sanity:** minimale Referenz mit explizitem Dictionary bzw. One-Hot-Key-Value-Speicher löst gültige Beispiele exakt. Das ist eine Datenprüfung, kein fairer lernbarer Modellvergleich. Noch kein Vorteil von SLRN behaupten.

---

## 5. Implementierungsaufträge und Unit-Tests

### 5.1 Repository und Tooling

Vorgeschlagenes Gerüst, noch nicht implementiert. Keine Änderung an TensorFold/vLLM oder selbst geschriebenen CUDA-Kernels im Pilot.

```text
slrn/
  README.md
  pyproject.toml
  configs/
    toy_A.yaml       # A-K
    toy_AT.yaml      # A-T
    toy_B.yaml
  slrn/
    model.py
    attention.py
    spectral_state.py
    matrix_state.py
    scan_ref.py
    scan_chunked.py
    train.py
  data/
    synthetic.py
    manifests/
  tests/
    test_data.py
    test_recurrence.py
    test_matrix_binding.py
    test_write_formula.py
    test_matched_read.py
    test_temporal_query.py
    test_real_lag_decoder.py  # beide Basen und θ=0-Parität
    test_phase_permutations.py
    test_legendre_ldn.py
    test_cross_candidate_metrics.py
    test_spacing_and_randomnear.py
    test_feature_parity.py
    test_causality.py
    test_state_commit.py
    test_parity.py
    test_gradients.py
  eval/
    retrieval.py
    capacity_curve.py
    spacing.py
    extrapolation.py
    overwrite.py
    perf.py
  runs/<run_id>/
    config.yaml
    environment.json
    git_commit.txt
    data_manifest.json
    metrics.jsonl
    checkpoint.pt
    report.json
  reports/
    comparison.csv
    decisions.md
```

Zunächst PyTorch mit standardmäßigen Tensoroperationen. Profiliere vor Optimierungen. ARM64/GB10-kompatible Torch-/CUDA-Version überprüfen, dokumentieren und pinnen. Verwende den passenden tatsächlichen Systemstand, keine blind übernommene CUDA-Versionsnummer.

Vorgeschlagene CLI nach Implementierung:

```bash
python -m pytest -q
python -m slrn.train --config configs/toy_A.yaml --variant T0 --seed 11
python -m slrn.train --config configs/toy_AT.yaml --variant T0 --seed 11
python -m eval.capacity_curve --run runs/<run_id> --length 512 --pairs 1,2,4,8,16,32,64,128
python -m eval.extrapolation --run runs/<run_id> --lengths 2048,8192 --pairs 16
python -m eval.perf --run runs/<run_id> --batch 1 --lengths 512,2048,8192
```

### 5.2 Verbindliche Unit-Tests

| Test | Abnahme |
|---|---|
| Oracle / Daten | Ein exaktes Dictionary löst A-K/B, ein positionsadressiertes Array-Oracle löst A-T; Query-Ziele fehlen im Query-Input und werden nie als Antworten in die Sequenz eingefügt. Feste Cases für Filler, Mehrfachqueries, ungültige Query, Overwrite. |
| Distanz und Leckage | Wirklicher Query-Write-Lag stimmt; zukünftige Tokens und ferne Value-Intervention verändern T1-Logits nicht (FP32 innerhalb 1e-5, kurzer Referenzlauf). |
| Rotation | Bei a=1 und w=0 Norm über 1000 Schritte in FP32 relativ innerhalb 1e-3. |
| Zerfall | Referenzkurve für kurze und lange Halbwertszeiten; relative Toleranz 1e-4 bei repräsentativen, nicht nahe Null liegenden Werten. FP32 a<1 auch bei 4096. |
| D0-Parität | Ausschließlich theta auf 0 setzen: gleiche Projektions-, State- und Gate-Shapes; keine versteckte Kapazitätsänderung. |
| Write-Formel | Gegebene deterministische Feature-Vektoren und Matrizen, A0 additiv / D0/D1 multiplikativ genau gegen Abschnitt 2.4 prüfen; Write-Norm ≤1, Nicht-Writes exakt Null. D0/D1 Write vor Rotation bitgleich bei identischen Gewichten und Fixture-Features (nicht notwendigerweise nach unabhängigem Training). |
| Matched Read / Unbinding | Ein einzelner Write mit deterministischen bipolaren Faktoren ergibt bei q=k den erwarteten Value-Faktor vor Gate/Projektion (inkl. Write-Skalierung und Decay); tanh-Faktoren ergeben analytisch a(k)^2 ⊙ b(v). Überprüfe Parameteridentität von U_k im Write/Read sowie dass verschiedene q tatsächlich unterschiedliche koordinatenweise Masken vor der Rang-32-Reduktion erzeugen. A0/D0/D1 gleiche Read-Form; D1-U behält Unbinding. |
| Gemeinsamer Ridge-Lag-Decoder | FP64/complex128 Normalgleichung und Residuum für beide Basen prüfen; RMS(abs c)=1, abs(c)≤4 und endlich für alle 0–511 Lags, kein zusätzlicher dynamischer State. θ=0 im D1-L-Code reproduziert D0-L (c_im=0; Skalierung kommutiert mit Unbinding); identische λ für beide Basen. Fixture für bekannte komplexe Writes: vor Unbinding/Gate/Projektion Vergleich gegen Σ_d conj(c_j)a_j^d exp(iθ_j d) w_{t−d,j}; bei uniformem Gate und identischen Writes gegen h_Δ(d). Besonders d=Δ, Δ±1 und junge Lags prüfen; Vorzeichen-/Konjugations- und Doppelrotationsfehler explizit testen. |
| Legendre/LMU-State | A_d,b_d und B_L gegen FP64-ZOH-Referenz; stable spectral radius, Impulsantwort für d=0..511, gleiches normiertes Ridge-Read-Verfahren, Realwertigkeit, Norm(b_d)=1, Write-Norm≤1, 16×16 FP32-Bytes. Einzel-/Mehrfachwrite-Read gegen analytische Summe, Query/Filler ohne Write, Padding/Reset, keine zusätzliche History. Payloadbreite 16; natürliche Parameter und statische Konstanten gesondert zählen. |
| Cross-Candidate- und Gain-Diagnose | Seen 12, Hold-out 6 geordnete Paare (Diagonal ausgeschlossen); Median/Maximum von abs(h_Δ(d))/abs(h_Δ(Δ)) gegen ungerundete Referenz für D0-L/D1-L beide P, L16-L und Plain-Phase; Gain und Nahe-Lag-Diagnose getrennt. Zerlege eingefrorene Modell-Forward-Beiträge in Ziel/Kandidaten/Rest; Summe stimmt vor/nach linearem Read in Toleranz mit geloggtem Gesamtread überein; keine Ziel-IDs im Forward. |
| Spacing-/RandomNear-Diagnose | Basis-Responses über alle 97 Ziel-Lags, beide Seiten, s=1…64, Tabelle 2.4c; feste FP64-Referenz und exakte AT-Spacing-Paare. Prüfe je History N=2, beide Kandidaten, symmetrische Zielwahl, genaue Lag-Differenz, konstantes t bei Query-Intervention, Ausschluss der sieben exakten Query-Offsets aus Training/Validation und Haupt-Hold-out, d_train und Abstand zum Haupt-Hold-out gegen die Tabelle in 4.2b, Kontraste s=8/16 gegen s=32 einschließlich fixer Anker-Zielgruppe prüfen; keine Annahme der Feature-Distributionstrennung. AT-RandomNear: Fixtures mit näherem erzwungenem Kandidat als Zufallswrite, jüngeren/älteren Zufallswrites, Ties und R=∅; Bins/Counts/Pairing korrekt. |
| Frequenzpermutation und Filterdiagnostik | Die beiden festen Arrays aus 2.4a, nicht invers, über alle Modi prüfen. Test bei je einem Lag auf beide Real-/Imaginärkoordinaten, archivierte h-Kurven und Kennzahlen für beide Faktoren in FP64 gegen Referenz (auf gerundete Tabelleneinträge nur grob, ungerundete Fixture mit enger Toleranz). Ausschließlich bekannte Basen und öffentliche Lags, keine Target-Daten. Beide Permutationen sind Konfigurationsfaktoren für A-T; kein nachträglicher Seed-Wechsel. |
| Zeitkandidaten / Query-Intervention | Prüfe m=min(N,3) zulässige Kandidatenwrites in jedem Split, Ziel-Δ uniform unter diesen, übrige Writes außerhalb aller zulässigen Offsetpositionen. Gezielte Änderung von Δ auf anderen Kandidaten bei unveränderter History ergibt richtigen anderen Oracle-Value; keine Kopien in die Hauptstichprobe. |
| Held-out-Offsets | Assert train/validation öffentliche Offsets ∩ {144,176,208} leer; getrennte RNG-Streams/Manifest-Hashes, gleiche 512er Kontextlängen und N-Bins, kein Training/Checkpointwahl auf Hold-out. D0-L, D1-L und L16-L rechnen Δ über dieselbe Ridge-Regel direkt, keine der vier Seen-Klassen. Alle neun Modellfamilien und zehn Trainingskonfigurationen erhalten identische öffentliche Query-Inputs. |
| Zeitadressierung / Phasenkorrektur | Oracle an t−Δ; genau N vorangehende Writes, deren Key stets TIME ist. Einzelwrite bei verschiedenen bekannten Lags: analytische Plain-Phase-Fixture (D1-T-phase, nicht Hauptdecoder) nach R(−Δθ) entspricht D0 vor Unbinding/Projektion (FP32 innerhalb Referenztoleranz). Falscher Offset lässt relative Phase bestehen; bei zwei Writes Vergleich mit analytischer Summe. Bei θ=0 ist Alignment Identität. A-K-Read unabhängig von hypothetischem/privatem Ziel-Lag; keine Leak-Felder im Forward. |
| Offset-Parität | T0/T1 und alle Memory-Varianten erhalten dieselben öffentlichen ell-Features, nur in A-T an gültigen Queries. A-K/B ell=0. Fern-Value-Intervention in A-T verändert T1-Logits nicht; Änderung der öffentlichen Query Δ macht einen anderen gültigen Ziel-Write zur Antwort. |
| Feature-Parität | Alle Memory-Varianten erhalten in A dieselben getrennten Input-Key-/Value-/Query-Features; bei identischem Feature-Input keine ziel- oder variantspezifischen Zusatzfelder. B-Adapter liest nur u. Gleiche Query-Positionen und Masken. |
| M0-Binding | Zwei orthogonale Basis-Keys mit unterschiedlichen Values speichern; passende Queries geben ihre Values exakt zurück; Value-Permutation ändert das passende Readout. Separat Zufalls-Keys und RMS-Crosstalk-Näherung prüfen. |
| M0-d-Zerfall | Dieselben Weights/Writes und State-Initialisierung wie M0; bei a_row=1 bitgleich zum M0-Referenzschritt, mit a_row im Test Zerfall je Matrixzeile gleich dem jeweiligen Vektormodus. |
| State-Budget | A0/D0/D1/D0-L/D1-L/L16-L/M0/M0-d je Block exakt 256 aktive FP32-Koordinaten = 1024 Byte, keine versteckten persistenten Normalisierer/Slots. Physische Allocator-Kosten zusätzlich messen. |
| Kapazitäts-/Extrapolation-Fixtures | Sweep-N entspricht ausgewiesener Zahl geschriebener Bindungen; bei A3-L/A4-L bleibt Lag und Paarzahl wie A1-H1, bei A3-D/A4-D ändern nur vereinbarte Distanz/Länge; keine Antwort-Lecks. |
| Scan-Parität | Sequentieller FP32-Update vs. Chunk-Scan: rtol=1e-4, atol=1e-5 für kleine Tensoren; Chunk-/Reset-Grenzen prüfen. |
| Gradient | Kleine FP64 finite Differenz vs. Autograd (rtol=1e-3, atol=1e-5), keine NaN/Inf. |
| Prefill/Decode | Vollsequenz und inkrementelle Verarbeitung liefern gleiche States/KV und Logits innerhalb kalibrierter Toleranz; starte FP32, Mixed Precision gesondert. |
| Write / Commit | WRITE genau einmal, QUERY/FILLER kein Write, aber Zeitdämpfung genau einmal pro Block/Position; unabhängige Sequenzen/reset masks. |
| Stabilität | 32K–128K Update-Schritte mit begrenzten Eingaben; keine NaN/Inf, State-/Write-Normen und Gate-Sättigung erfassen. |

Test auch Batches mit gemischten Längen, Padding-Masken und gepackten Dokumentgrenzen. Kein intersequenzieller State- oder Cache-Austausch. Mixed Precision muss dieselbe Semantik und insbesondere die Zerfallskurve erhalten.

---

## 6. Etappen, Budget und Go/No-Go

### G0 – Infrastruktur und Referenz (vor GPU-Training)

1. GPU, Treiber, CUDA/Torch, Python, ARM64-Kernelunterstützung, verfügbare Speicher- und Strommessung erfassen. Git-Commit, Config, Datenmanifest und Seed-Set protokollieren.
2. GEMM, Autograd, BF16/FP32 und kausale SDPA kurz prüfen.
3. T0/T1 implementieren, Oracle-/Daten-/Causality-Tests zuerst schreiben.
4. Kleines festes Sample bewusst overfitten; Loss muss sinken. Das ist eine Lernprüfung, keine Generalisierungsmessung.
5. Preflight-Durchsatz exklusiv messen (Abschnitt 7).

**Go:** Lauffähige Referenz, reproduzierbarer kurzer Lauf, keine NaN/Inf, Tests zu Leckage/Reset bestehen. Sonst keine Architekturbewertung.

### G1 – State-Korrektheit

A0/D0/D1/M0/M0-d zunächst als isolierte FP32-Referenzen ohne vollständiges Sprachmodell implementieren. Exakte Writes, gemeinsamen Feature-Zugang und gematchten Matrixzerfall vor dem ersten Training abnehmen. Die Kernaspekte testen: Rotation, Zerfall, State-/Chunk-Parität, Gradient, Kausalität und Commit/Reset. Anschließend integrieren und T0/T1/A0/D0/D1/M0/M0-d mit denselben Toy-Daten overfitten.

**Go:** Die Unit-Tests aus 5.2 bestehen. Ein FP32-Referenzmodell ist Pflicht, bevor BF16, Chunk-Scan oder andere Optimierungen verwendet werden.

### G2a – Ein-Seed-Screening (A-K und A-T)

1. Zunächst A-K, dann A-T mit eigenem Datengenerator und frischen Seeds/Checkpoints (Seed-ID 11 je Arm). In jedem Arm T0 und T1 zuerst trainieren. Zwischenmessungen nach 0,25M, 0,5M, 1M Positionen ausschließlich als Smoke-/Lernkurvenprüfung. Mindestens 4 Mio. Positionen sind das geplante Screening-Budget, nicht eine optionale Verlängerung nach einem Fehlschlag.
2. Wenn T0 bei 4M auf der jeweiligen Validation-Fernaufgabe (A-K: 512, 16 Paare, Lag 128–255; A-T: 512, 4 Writes, die vier definierten Fern-Offsets) die vorab fixierten 90 % nicht erreicht, gemeinsame Eskalationsstufe innerhalb dieses Arms auf 10M Positionen (aus denselben fortgesetzten Checkpoints, sofern kein Trainingsfehler). Wenn T0 auf 10M nicht lernfähig ist, Daten/Architektur prüfen. Dasselbe Budget-Step-up innerhalb des Arms auslösen, falls T1 in der Nah-Validation die 90 % nicht erreicht. Ein gesonderter Lernratensweep nur mit gleichem Suchbudget für alle Kandidaten; Änderungen und verwendete Validation dokumentieren. **Lernratenplan (v0.11, fixiert):** Der Plan ist für alle Läufe einmalig über `escalation_limit_positions` (10M, rund 2442 Updates) definiert: linearer Warmup über die ersten 5 % (122 Updates), danach konstante Peak-LR, kein Decay. Damit sind 4M-Checkpoints exakte Präfixe der 10M-Läufe; die Eskalation setzt mit demselben Plan fort, und jede Variante, die mit einem fortgesetzten T0 verglichen wird, hat denselben Trainingspräfix. Keine Neuberechnung des Warmups für 977 bzw. 2442 Schritte. **Volle Updates (v0.11):** Budgets zählen in vollen Updates: 977 bzw. 2442 Updates zu 4096 Positionen, also tatsächlich 4.001.792 bzw. 10.002.432 Positionen; kein angebrochener letzter Batch (bei exakt 4M blieben nach Update 976 nur 2304 Positionen). Tatsächliche Positionen und Updates loggen. Die Eskalation setzt Optimizer-Zustand, Update-Zähler, RNG und Daten-Cursor fort. G1-Prüfung: Update 978 eines fortgesetzten Laufs ist identisch mit einem ununterbrochenen Lauf. Das T0-Fern-Gate für die Eskalation verwendet ebenfalls die Volllast-Zellen aus 4.1.
3. In A-K A0/D0/D1/M0/M0-d; in A-T A0/D0/D0-L/D1-L-P1/D1-L-P2/L16-L/M0/M0-d mit Seed 11 unter dem für T0/T1 festgelegten identischen Endbudget trainieren; auch dort 1M als Zwischenmessung, nicht als Architekturaussage. Bei einem geänderten für T0 hinreichenden Endbudget alle Kandidaten auf gleiches Budget bringen. Keine Auswahl aus kurzer oder längerer Lernkurve basierend auf Testwerten.
4. Stratifizierte Datenverteilung über Paarzahl und Lag, tatsächliche Sequenzen/Queries/Updates pro Bin ausweisen. Kapazitätssweep (1–128) bei Länge 512 und jeweiligem Fern-Lag-Bin für alle sieben A-K- und zehn A-T-Trainingskonfigurationen, mit separatem Seen-/Held-out-Split in A-T; Write-/Feature-Parität, M0/M0-d-Binding, Crosstalk und State-Bytes diagnostizieren.

Bei 4M/10M Positionen und effektivem Batch 4096 sind es ungefähr 977/2442 Updates je Variante. Gesamt-Screeningbudget: A-K sieben Varianten, 28M bis 70M Positionen; A-T neun Modellfamilien, zehn Konfigurationen (beide Permutationen D1-L, D0-L und L16-L), 40M bis 100M. Zusammen etwa 68M bis etwa 170M Positionen (exakt 68.030.464 bzw. 170.041.344 bei vollen Updates; ein Seed, vor Evaluation). Der Held-out-Split und AT-Spacing/AT-RandomNear kosten zusätzliche Evaluation bzw. Auswertung, kein Training; AT-Spacing 3000 zusätzliche unabhängige Sequenzen je Modell/Eval-Seed und Phase, AT-RandomNear nutzt AT1-Fälle. 1M nicht zusätzlich rechnen, wenn der Smoke-Checkpoint fortgesetzt wird. Plane Überprüfung, Checkpoints, Evaluation und Reserve separat. Spark-Zeit aus Preflight-Raten jeder Variante berechnen (Abschnitt 7).

**Plausibilität:** T0 löst Nah- und Fernabfragen, T1 löst Nahabfragen (Ziel ≥90 %) und liegt bei gültigen Fernabfragen ungefähr auf Zufallsniveau. Für T1 Fern soll obere 95-%-Konfidenzgrenze nahe der Zufallsrate bleiben (vorab definierte Toleranz +1 Prozentpunkt); Interventions-Leckageprüfung muss unabhängig davon immer bestehen. Ein höherer Fernscore erfordert Ursachenanalyse. M0/M0-d sind Bindungs-/Decay-Kontrollen, keine Mindest-Accuracy-Obergrenzen bei N=16. Plausibilität separat je Arm beurteilen; ein auf 512 untertrainiertes oder erfolgloses T0 in A-T stoppt nicht H1 bzw. H2-K in A-K. D0/D1-Floor in A-K bzw. D0-L/D1-L/L16-L-Floor in A-T trotz bestandenem Einzelwrite-Unbinding erfordert Kapazitätsdiagnostik; kein positiver oder negativer Phasenbeweis.

### G2b – Gepaarte Bestätigung und Kapazitätskurve (A)

Trainiere finale Kandidaten mit Seeds 11, 23 und 47 auf denselben Train-/Validation-Streams je Seed. Evaluation H1/H2-K/H2-T ausschließlich auf 512, je Arm mit eigenen Checkpoints. A-K und A-T-seen haben trainierte Distanzen; A-T-holdout ist gezielte Interpolation auf ungesehenen Abfrage-Lags. Fahre alle Hauptvergleiche und Kapazitätskurven der sieben A-K-Varianten bzw. zehn A-T-Trainingskonfigurationen (2.4a/3.1), mind. 1–128 Paare/Writes. Ergänze D1-U, D0-I und LRU-artige Kontrollen, sofern die Phasenhypothese ein positives oder unklares Signal zeigt. D1 in A-K wie bisher zusätzlich mit zweiter vorab festgelegter Periodenpermutation testen. A-T bei jedem Bestätigungsseed beide D1-L-Permutationen, mit demselben D0-L-Checkpoint pro Seed; beide separat berichten und im Hauptkontrast gleich gewichten.

**H1 (D1−T0):**

- Primärer Fern-Retrieval-Test: Kontext 512, 16 Paarbindungen, Lag 128–255. T0 muss zunächst selbst eine brauchbare Genauigkeit erreichen (vorab 90 % als Ziel auf Validation und dem festgeschriebenen Test). Wenn T0 auf dieser In-Distribution-Aufgabe scheitert, H1 dort als **unentschieden** markieren. Ein T0-Scheitern an 2048/8192 ist dagegen nur ein E1-Resultat.
- Nichtunterlegenheit: untere Grenze des gepaarten 95-%-Konfidenzintervalls der Accuracy-Differenz D1−T0 liegt über −2 Prozentpunkten.
- Mindestens 2× weniger gemessener persistenter Kontextspeicher gegenüber T0 bei gleicher Präzision, Batchgröße und Kontextlänge. Zusätzlich D0, A0, M0 und M0-d gegen T0 sowie alle Memory-Modelle gegen T1 ausweisen.
- H1 setzt kein besseres Timing voraus. Falls Latenz nicht sinkt, als Gedächtniskapazitäts-/Speicherergebnis, nicht als Inferenzbeschleunigung, berichten.

**H2-K und H2-T-seen / H2-T-holdout (getrennte, gerichtete Vorhersagen):**

- A2-H2-K unverändert: 512, N=4/16, Lag 128–255 unbekannt für den Read. Primär D1−D0. Erwartung keiner oder negativer praktischer Effekt.
- AT2-seen: 512, N=2/4, Δ=128,160,192,224 (trainiert). AT2-holdout: 512, N=2/4, Δ=144,176,208 (nicht als Query trainiert oder validiert, keine Checkpointwahl darauf). In beiden primär D1-L−D0-L mit der **identischen analytischen Ridge-Regel**; positive Differenz ist aufgrund der präregistrierten Cross-Candidate-Algebra erwartete Arbeitshypothese, kein Neuheitsnachweis. D0-L wird nahe dem Kandidaten-Rater erwartet, sofern gelernte Kanäle das Basisdefizit nicht kompensieren; D0-L−D0 muss zusätzlich gemessen werden. Die m gleichberechtigten Kandidaten im Generator und die Δ-Interventionsdiagnose sind verpflichtend, damit geringe Last keinen Query-ignorierenden Shortcut erzeugt. N=16 bleibt obligatorischer sekundärer Stresstest; ein Boden dort ist keine nachträgliche Widerlegung oder Bestätigung des N2/4-Haupttests.
- Pro A-K Effekt E_K=(ΔAccuracy_N4+ΔAccuracy_N16)/2 wie bisher. Pro Zeit-Split und Permutation p ∈ {P1,P2}: E_T,p=(ΔAccuracy_N2,p+ΔAccuracy_N4,p)/2; innerhalb einer N-Zelle die Offsets gleich gewichten. Der präregistrierte Hauptzeitkontrast E_T=(E_T,P1+E_T,P2)/2, gleicher D0-L-Vergleich (nicht doppelt als unabhängige Beobachtung zählen). Beide Permutationseffekte, alle N-Zellen und alle Seeds separat berichten. E_T,P2−E_T,P1 samt gepaartem 95-%-CI zusätzlich deskriptiv als expliziter Effekt der Modalzuordnung. Kein Pooling, das ein Vorzeichenwechsel zwischen P1 und P2 verdeckt; positives Mittel mit gegensätzlichen Effekten ist **permutationsabhängig**, keine robuste Phasenbestätigung.
- Praktische Effektgröße ±3 pp. Positives Signal: E≥3 pp, untere simultane CI-Grenze >0, stabile Richtung über Bestätigungsseeds; in A-T zusätzlich beide Permutationseffekte positiv, in A-K wie bisher zweite Permutation als Robustheitscheck. Mindestvorteil 3 pp nur wenn untere Grenze ≥3 pp. Ein Nachteil ist analog E≤−3 pp und obere Grenze <0; für robusten Zeit-Nachteil beide Permutationseffekte negativ. Null-/Äquivalenzbefund nur wenn CI vollständig innerhalb [−2,+2] pp liegt; für A-T zusätzlich beide einzelnen Permutationsintervalle mit derselben simultanen Entscheidungsspanne vereinbar (ansonsten heterogen bzw. unentschieden). Bloß nicht signifikant bedeutet unentschieden. Kleinere signifikante Unterschiede ohne praktische Schwelle getrennt ausweisen. H2-K-Nachteil stützt Vorhersage, positiver Key-Effekt widerspricht ihr.
- Drei vorab definierte primäre H2-Effekte bilden wie in v0.6 eine Familie: gewöhnliche gepaarte 95-%-CIs deskriptiv, zusätzlich simultane 98,333-%-CIs (Bonferroni, 0,05/3), auf die die formalen Entscheidungen oben angewandt werden. Die separaten Permutationseffekte sind vorab definierte Robustheitsdiagnostik, keine zusätzlichen formalen Signifikanzclaims. Boden-/Deckeneffekt nach 4.2 pro Vergleich/Split/Permutation in den jeweiligen Hauptzellen hat Vorrang: bei beiden primären Modellen in beiden Zellen ≤10 % bzw. ≥97 % kein belastbarer Befund für diese Permutation; bei nur einer problematischen Zelle unverändertes Mittel und Einzelzellen berichten. Wenn ein Zeitfaktor nicht auswertbar ist, kein Ersatz/kein Neugewicht des Hauptkontrasts; robustes Urteil unentschieden. T0-Scheitern im Hold-out allein macht den relativen Ridge-Interpolationstest nicht unbrauchbar, verhindert aber den Nachweis praktischer Nichtunterlegenheit bei verlässlicher Referenz in diesem Split.
- Ein Erfolg nur in Seen bestätigt keine Offset-Generalisation. Ein Erfolg nur gegenüber D0, nicht D0-L, bestätigt lediglich, dass ein expliziter Zeit-Read nützlich ist. Wenn D0-L unter D0 fällt, D0 ausdrücklich als stärkere empirische Referenz berichten; wenn D1-L auch D0 nicht schlägt, kein konsistenter Phasenvorteil. Beide Zeit-Haupttests positiv und richtungsstabil über P1/P2 → erwartete, auf rotierende vs. nichtrotierende diagonale Exponentialbasen eingegrenzte Replikation unter der konkreten Hybrid-/Binding-Konfiguration. Kein neuer allgemeiner Befund zu reellen/komplexen Gedächtnissen, kein Architekturvorteil gegen L16-L, T0 oder weitere bestehende Zeitgedächtnisse. A-T unterscheidet sich im Basisspektrum, aber die abgeleiteten Ridge-Koeffizienten sind notwendigerweise verschieden. Kein nachträgliches Aussuchen eines Kurvenpunkts, Offset-Bins, Permutation oder λ.
- D0-L−D0, bei Bedarf D1-L−D1-T-phase / D1-T-noalign mit identischer Permutation und Endbudget sind sekundäre mechanistische Vergleiche. Filterdiagnostik 2.4a/2.4b zuerst: Cross-Candidate als primäre algebraische Vorhersage, Nearby/Side-Lobes als Zusatz. Nach Training dieselben Metriken konditional auf Distraktor-Alter, Abstand, Zielgain, Write-/State-/Memory-Read-/Residual-Normen und tatsächliche gelernte Query-Gates auswerten. Kein Trainingsbudget oder primärer N-Wert nach beobachtetem Filter-/Retrieval-Sieg ändern. Die N2/4-Entscheidung ist vor Modelltraining aus algebraischer Interferenz-Prognose festgelegt.

**Verbindlicher stärkerer Zeitvergleich H-T-Leg (sekundär, interpretationsentscheidend):**
- L16-L in A-T bereits beim Seed-11-Screening und bei allen Bestätigungsseeds trainieren, gleiche Datensequenzen, gemeinsame Budgetstufe, gleiche 1024 dynamische B/Block und lokales Fenster. Kein nachträgliches Entfernen aufgrund erwarteter oder beobachteter Überlegenheit. N2/4, Seen/Hold-out, P1/P2 separat und gleich gewichtetes Mittel D1-L−L16-L, zusätzlich D0-L−L16-L, L16-L−T0. Gepaarte 95-%-CIs deskriptiv wie 7.1, dieselben gezogenen Sequenz-IDs bei beiden P-Kontrasten; Parameter-, FLOP-, Laufzeit- und statische bzw. dynamische Speicherberichte, T0-Referenz und vollständige Kapazitätskurve. Kein zusätzliches formales H2-Signifikanzversprechen: die drei bisherigen H2-Effekte bleiben unverändert Bonferroni-korrigiert. Falls ein Vorteil gegen L16-L als bestätigender, publikationsrelevanter Claim untersucht werden soll, neue unabhängige Bestätigung mit vorab definiertem Effekt und Korrektur. Keine neuen formalen Schlüsse aus deskriptiven CIs.
- Vorab keine D1-L-Überlegenheit gegen L16-L behaupten; die skalare Cross-Candidate-Diagnose sagt bei den registrierten 32er-Offset-Gittern bessere Trennschärfe für L16-L voraus; bei 8/16 Schritten dagegen für beide D1-L-Permutationen, bei 24 nur P1. AT-Spacing und AT-RandomNear als verpflichtende sekundäre Diagnostik auswerten: pro Abstand und pro Zufallswrite-Bin die Modellrangfolge, den Zielgain, die tatsächlichen Interferenzen und die gepaarten Differenzen berichten. Für AT-Spacing zusätzlich Abstand zum nächsten trainierten Offset und die modellinternen 8/16-minus-32-Kontraste einschließlich Δ=177 (4.2b); 32 ist eine Referenz für den trainierten Fern-Abstand, nicht für exakt trainierte Query-Lags. AT-Spacing bleibt ein Auflösungstest und wird nicht als Interpolationstest interpretiert. Keine Schlussfolgerung einer generell stärkeren oder schwächeren Basis aus einem einzelnen Grid; bei unterschiedlichen Rangfolgen abstandsabhängige Paretofront statt Gesamtsieger. Wenn D1-L nur D0-L schlägt, aber nicht L16-L praktisch konkurriert, ist das die erwartete Schwäche exponentieller Decay-Basen, **kein besonderer Vorteil von SLRN**. L16-L könnte seinerseits an geringem Gain oder engerem Payload leiden; bei Nichterreichen der Plausibilitätskriterien alle Resultate berichten und nicht aus einem undertrained Kontrollmodell eine Überlegenheitsbehauptung ableiten; untersuche Normen und Encoder-/Rechenunterschiede, nicht als Beweis gegen Legendre lesen. Falls D1-L vergleichbare Qualität bei signifikant besserer gemessener Zeit/State-Kosten erreicht, ist das ein praktisches Signal für einen gesonderten Paretovergleich, kein Theorie-/Neuheitsbeweis. L16-L kann auch eine bessere Qualität-/Ressourcen-Front liefern; diesen Ausgang gleichwertig berichten.
- A-K bleibt unabhängig. Wenn das GB10-Budget nicht für die zehn A-T-Konfigurationen reicht, A-T als Ganzes verschieben oder ausdrücklich als eingegrenzte Exponentialbasis-Replikation ohne Anspruch auf konkurrenzfähige Zeitarchitektur kennzeichnen; **nicht** L16-L stillschweigend entfernen oder den starken Test als erledigt verbuchen.

**Praktische Referenz H1-T (separater sekundärer Go/No-Go, keine Neuheitsentscheidung):**
- T0 erhält wie jedes Modell denselben öffentlichen Δ. Für Seen/Hold-out bei N=4 (und N=16 als Stress) T0-Accuracy, D0-L−T0, L16-L−T0 und D1-L−T0 für beide Permutationen mit gepaarten 95-%-CIs deskriptiv berichten, zusätzlich gemessene persistente Kontextbytes, Peak-Speicher, Latenz und Rechenaufwand. Vorab definierte praktische Orientierung wie H1: T0 ≥90 % Accuracy, untere CI-Grenze Kandidat−T0 >−2 pp und mindestens 2× weniger gemessene persistente Kontextbytes. Je Split ausweisen; bei nicht brauchbarem T0 keine Aussage über Nichtunterlegenheit. Für einen späteren eigenständigen formalen H1-T-Nachweis ein neues Confirmatory-Manifest mit angepasster Multiplikitätskontrolle festlegen.
- Gewinnt D1-L gegen D0-L, bleibt aber weit unter T0, liegt kein praktischer Qualitäts-/Speicher-Erfolg vor. Besteht D0-L die praktische Schwelle besser oder gleich gut, bevorzugt zunächst die einfachere reelle Lösung. Besteht L16-L die Schwelle besser oder gleich gut, bevorzugt zunächst den leistungsfähigeren bzw. effizienteren etablierten Ansatz. Besteht D1-L die Schwelle, zusätzlich den verpflichtenden L16-L-Vergleich (H-T-Leg), reale Rechen-/Speicherzeiten und die noch ausstehenden HiPPO-/FouT/S4-Kontrollen berücksichtigen, bevor von Neuheit gesprochen wird. H1 in A-K bleibt unverändert.

**H-Bind und H-Decay (verbindliche Kontrollen):**

- **D0−A0:** gleicher Readout, gleiche Zerfallsgruppe, gleiche Feature-Projektionen, gleiche Initialization, State-Bytes und Write-Normobergrenze. Einzig die additive vs. multiplikative Bindungsform verschieden (tatsächliche Write-Amplitude mitberichten). Kapazitätskurve, K90/K50, gepaarte Differenz bei 4 und 16 Paaren; eigener Kontrollvergleich, kein Ersatz für H2.
- **M0-d vs. D0/D1:** exakt 1024 aktive FP32-Bytes State pro Block, gleiches Zerfallsraster auf 16 Koordinatengruppen/Zeilen, gemeinsame Key-/Value-/Query-Features, gleiche Daten und Lags. Matrix- und Vektor-Readout/Write-Architektur unterscheiden sich weiterhin. K90/K50 und alle Kurvenpunkte, insbesondere 1/2/4/8/16. Ein Vorsprung illustriert Storage-/Readout-Unterschiede, isoliert nicht nur Binding.
- **M0-d−M0** (v0.11: Vorzeichen einheitlich wie in 1.1)**:** identische Gewichte beim selben Seed, identischer Matrix-Write/-Readout, nur Dämpfung verändert. Signale/Interferenz über Lag und Last vergleichen; berichtete Effekte von Matrixarchitektur und Decay getrennt halten.
- Für beide Matrixmodelle Crosstalk/Signal-Verhältnis, Key-Gram-Statistik und State-Normen nach 2.5 messen. Bei 16 zufälligen unabhängigen normierten Keys in 16 Dimensionen kann Crosstalk in der Größenordnung des Sollsignals liegen; M0 ist kein starker Recall-Ceiling. Ein Boden bei allen komprimierten Kandidaten macht hohe Lasten für H2 uninformativ; bei niedrigeren Lasten gezielt prüfen und auch negative Resultate berichten.
- Wenn D0/D1 am Boden liegen, während M0-d bei gleichem Zerfall funktioniert, ist das ein Hinweis auf einen State-/Readout-/Binding-Bottleneck, kein Beweis gegen Rotation. Da D0/D1 in v0.5 bereits explizit und mit gematchtem Read multiplikativ binden, wird nicht erneut eine undefinierte optionale Write-Formel eingeführt. Weitere Architekturänderungen als neue, kontrollierte Versuche dokumentieren.

H2a (D1−D1-U) wird separat je Aufgabenarm mit gleicher Testlogik ausgewertet; Unbinding und in A-T Alignment bleiben in D1-U aktiv. Falls D1 und D0 ähnlich sind, aber Gating hilft, ist das ein Readout- und kein Phasenergebnis.

### G2-E – Getrennte Längenextrapolation

Erst eingefrorene Checkpoints aus G2b verwenden. A3-L/A3-D aus Abschnitt 4.2a durchführen; anschließend A4-L/A4-D als Stress-Test bei ausreichendem Budget. Feste Last (16 Paare), fixe Prüfdaten, gleiche K/V-/State-Precision. Bekannte Lags und neue Lags separat ausweisen. Keine Veränderung der trainierten Gewichte, RoPE-Skalierung oder State-Frequenzen nach Ansicht der Testwerte.

Nur A-K: Ergebnis ist ein eigenständiger E1-Report: Accuracy, absoluter Abfall relativ zu passenden 512er-Fällen, Speicher, Laufzeit je Länge; T0-Abfall getrennt von Hybrid-Abfall. Ein Scheitern an Extrapolation berührt die In-Distribution-H1/H2-Entscheidung nicht. Ein optionaler A5-Lauf mit Trainingslänge 2048 erfolgt nur nach neuem Budgetentscheid und getrennt dokumentiert.

### G2c – Binding und Overwrite (B)

Erst nach A Experiment B implementieren und identische Varianten mit paarweisem Roh-Tokenformat trainieren. Die Hauptfrage ist, ob der spektrale Effekt bei **erlerntem Binding** bestehen bleibt. Overwrite als getrennte Taskfamilie mit Last-Write-Wins testen und Fehler nach Write-Interferenz aufteilen.

**Go für die weitere Forschung:** Positives H1, ein positives H2-T-seen/holdout-Signal zur weiteren Zeitgedächtnisforschung oder ein bestätigter unerwartet positiver H2-K-Befund, keine Leckage, reproduzierbare Ergebnisse der Kontrolltests, und eine dokumentierte Erklärung für gegebenenfalls schwächere Binding-/Overwrite-Leistung. Ein Scheitern von H2 bei erfolgreichem H1 bedeutet, dass ein reeller Hybrid weiter untersucht werden kann; es rechtfertigt keine Behauptung einer neuen spektralen Architektur. Bei Bodenbedingungen und erfolgreichem M0 zunächst Binding verbessern. Ohne belastbare Toy-Retrieval-Funktion kein Sprachtraining; ein reines Zeit-Phasensignal ohne praktische T0-Nähe, konkurrenzfähige Ergebnisse gegen L16-L und weitere etablierte Zeitbasisverfahren reicht nicht zur Freigabe von Sprachtraining oder Neuheitsbehauptungen; Extrapolation ist ein separates Ergebnis, kein nachträgliches G2-H1/H2-Gate.

---

## 7. Statistik und GPU-Messprotokoll

### 7.1 Stichprobengröße und Auswertung

Bei gepaarten Accuracy-Differenzen hängt die Unsicherheit von den diskordanten Fällen ab. Bei 1000 **unabhängigen** Fällen und ungefähr 25 % diskordanten Paaren beträgt die approximative 95-%-Halbbreite etwa 3,1 Prozentpunkte. Das ist in der Größenordnung des H2-Ziels. Bei 10000 unabhängigen Fällen wären es etwa 1 Prozentpunkt (gewöhnliches 95-%-CI; strengere simultane CIs entsprechend breiter). Mehrere Queries derselben Sequenz sind aber nicht unabhängig.

- Screening: mindestens 1000 gepaarte Queries je wichtigem Bin, verteilt über unabhängige Sequenzen.
- Bestätigung: plane zunächst 1000 unabhängige Sequenzen je primärer Testzelle (A-K: 4 bzw. 16 Paare; A-T: 2 bzw. 4 Writes, separat für jeden Offset-Split, gleichmäßig auf Offsets verteilt); bei notwendiger Präzision Anzahl Sequenzen anhand eines vorab festgelegten CI-Präzisionskriteriums bis zu 3000 erhöhen, z. B. Ziel-Halbbreite ≤1,5 Prozentpunkte beim primären gepaarten H2-Mittel je Arm, unter Berücksichtigung der simultanen CIs. Strebe mindestens etwa 10000 Queries im gesamten Hauptvergleich an, sofern sinnvoll. Bei geringer Paarzahl stehen weniger eindeutige Queries je Sequenz zur Verfügung. Entscheidend ist die Anzahl unabhängiger Sequenzen. Für zusätzliche Sweep-Zellen und E1 genügt anfangs ein kleinerer, vorher fixierter Stichprobenumfang; nicht alle explorativen Kurvenpunkte als formale Signifikanztests auslegen.
- Für 8192-Stress-Tests bei hohem Rechenbedarf kleinere, klar ausgewiesene Stichprobe (z. B. 200 Sequenzen). Kein gleichwertiger Konfidenzanspruch wie beim Haupttest.
- Gepaarter Cluster-Bootstrap über Sequenzen, innerhalb eines Seeds und jeder vorab fixierten Paarzahl; dieselben Sequenzen in beiden Modellen paaren. Für jeden der drei H2-Haupttests pro Bootstrap-Zug getrennt nach Aufgabenarm und Offset-Split das präregistrierte Mittel berechnen (A-K: N4/16; A-T: N2/4, beide festen Permutationen gleich gewichtet); in A-T innerhalb jeder N-Zelle nach Offset stratifizieren. Bei jedem Bootstrap-Zug dieselben gezogenen Sequenz-IDs für P1, P2 und das einmal trainierte D0-L verwenden, dadurch die Korrelation beider Kontraste erhalten; niemals P1/P2 als unabhängige Seeds oder zusätzliche unabhängige Testfälle behandeln. A-T hat genau eine Query pro Sequenz; 1000–3000 Sequenzen je Zelle entsprechen dort 1000–3000 Queries. Die ~10000-Query-Orientierung aus A-K nicht künstlich durch duplizierte A-T-Queries erreichen. K90/K50 als deskriptive diskrete Kapazitätsmaße aus denselben resampleten Kurven bestimmen. Queries innerhalb der Sequenz zusammen halten. Ergebnisse aller drei Seeds, Streuung und Konfidenzintervalle pro Seed zeigen. Ggf. hierarchische Bootstrap-Auswertung über Seeds/Sequenzen zusätzlich als Sensitivitätsanalyse; bei drei Seeds keine scheinpräzise Generalisierung behaupten.
- **Bestätigungs-CI über Seeds (v0.11, fixiert vor G2):** **Manifest-Politik:** Alle drei Bestätigungsseeds werden je Eval-Phase auf demselben Testmanifest ausgewertet. **Bootstrap:** In jeder Replikation die Sequenz-IDs je Stratum einmal ziehen und für alle drei Seeds, beide Modelle und beide Permutationen verwenden; je Seed den präregistrierten Effekt berechnen, die drei Seed-Effekte gleich gewichtet mitteln und erst dann Quantile bilden. Getrenntes Resampling je Seed bei geteiltem Manifest ist falsch: es entfernt die gemeinsame Fallschwierigkeit und kann das Entscheidungs-CI zu schmal machen. Ein Intervall mit Seeds als Zufallseffekt (hierarchischer Bootstrap über Seeds und Sequenzen) bleibt Sensitivitätsanalyse und ändert die Entscheidung nicht. **Präzisionsabschätzung:** Bei 25 % gepaarter Diskordanz, Mitteldifferenz null, unabhängigen N-Zellen und voll korrelierten P1/P2 beträgt die simultane 98,333-%-Halbbreite des Zwei-Zellen-Mittels bei 3000 Sequenzen je Zelle **je Seed** etwa 1,545 pp (gleich bei perfekter Korrelation der Seed-Kontraste). Für das Mittel über drei Seeds mit gleicher Korrelation ρ der Seed-Kontraste gilt 1,545·sqrt((1+2ρ)/3) pp, also 0,892 pp bei ρ=0. Das 1,5-pp-Ziel bezieht sich auf das Drei-Seed-Mittel. **Präzision nicht erreicht** bei der Obergrenze von 3000 Sequenzen ist ein registriertes Ergebnis: die erreichte Halbbreite berichten, keine weiteren Sequenzen nachziehen und die Entscheidungsregeln mit dem tatsächlichen Intervall anwenden.
- Neue Testfälle für nachfolgende Hypothesentests oder deren Testmanifest vorab festschreiben. Bestätigung nur für definierte Haupttests H1, H2-K, H2-T-seen und H2-T-holdout; H2-Familie wie G2b simultan absichern; übrige Sweep- und Extrapolationspunkte deskriptiv/explorativ ausweisen, bei mehreren formalen Zusatztests Multiplikität z. B. Holm-korrigieren. Genauigkeit, Fehlertypen, Loss / Query, absolute Differenzen in Prozentpunkten, Anzahl diskordanter Fälle, Speicher und Zeit berichten.
- Bei null korrekten Antworten ist Zeit pro korrekter Antwort nicht definiert. Falsche Fälle zählen zur gesamten Messzeit.

### 7.2 Spark-Preflight und Zeitbudget

Der veröffentlichte llm.mojo-Vergleich für einen GPT-2-ähnlichen Lauf auf GB10 berichtet ca. 30k Tokens/s mit optimierten BF16-Kernels und ungefähr 3,8× weniger mit PyTorch BF16 [12]. Das entspricht grob 8k Tokens/s als Orientierung eines **anderen Modells und einer anderen Konfiguration**. Kein gemessener Wert für SLRN. Kleine Toy-Modelle, Python-Overhead, Scan-Implementierung, Antwortmasken, FP32-State und andere Batchgrößen können stark abweichende Raten ergeben. Plane daher vom Start aus beide 4M-Screenings (sieben A-K- plus zehn A-T-Trainingskonfigurationen, insgesamt 68M Positionen), optional Step-up auf 10M je Arm (maximal 170M Positionen), jeweils Seed 11. GPU-Zeit = Summe über Varianten und Arme aus Budget/individuell gemessener Trainingsrate, plus Test-/Checkpointreserve (z. B. 25 % als Planungspuffer). Rein illustrative Größenordnung bei 8000 Positionen/s für jede Variante: ca. 2,36 h für 68M bzw. 5,90 h für 170M reine Trainingszeit; mit 25 % Reserve ca. 2,95 bzw. 7,38 h. Die dichte L16-L-Recurrence separat preflighten; sie kann erheblich andere Raten haben, die Zeiten sind keine Messung. Zusätzliche Held-out- und AT-Spacing-Evaluation (30.000 Sequenzen je Seed/Phase über zehn A-T-Konfigurationen, bei Kontext 512) aus gemessener Eval-Rate separat abschätzen; AT-RandomNear Auswertung derselben Fälle plus Offline-Diagnosezeit. Kein zusätzliches Modelltraining durch v0.9. Nicht als erwarteten SLRN-Durchsatz ausgeben; die neue Read-Operation und die geringere Query-Dichte in A-T können die Messwerte beeinflussen. Weitere Seeds und optionale Ablationen separat budgetieren.

Nur zur Dimensionierung: 100 Mio. Sprach-Tokens bei 8132 Tokens/s ≈ 3,4 h; 15 solche Läufe ≈ 51 h reine Trainingszeit ohne Evaluation, Lernratensuche und Checkpoints. Deshalb ist Sprachtraining nicht Teil dieses Pilots.

```text
Vergleichszeit (Sekunden) = Σ über Aufgabenarme, Varianten und Seeds
                          (N_train_positions / gemessene Rate)
```

**Preflight exklusiv auf dem Spark:** kein paralleler GPU-Inferenzjob, Build, Kompilierung oder schwere I/O. Erst kurze FP32- und BF16/FP32-State-Runs mit tatsächlicher Variante, Batchgröße und Backward + Optimizer messen. Mindestens fünf Warmup-Schritte, dann ausreichend lange Messung (z. B. 50 Schritte). Pro Variante Positionen/s, Query/s, GPU-Speicher und Wall Time erfassen. Plane restliches Budget daraus; Hardwarezeiten nicht aus theoretischen FPLOPS schätzen.

Stoppe bei numerischen Fehlern, nicht reproduzierbarem Benchmark, offensichtlicher Leckage oder fehlender T0-Lernbarkeit. Der definitive Pilotumfang sind die oben beschriebenen kleinen Budgets; jede Erweiterung über die gemeinsame 10M-Obergrenze benötigt einen dokumentierten neuen Versuchsentscheid.

### 7.3 Rechnerischer Speichervergleich des Toy-Modells

Annahmen: Batch 1, 2 Attention-Blöcke, 2 KV-Heads, Head-Dimension 64, BF16-KV (2 Byte), lokales W=32, M=16, C=8, FP32-State (4 Byte), ein Memory-State je Block (A0/D0/D1: 16×8×2 reell; M0/M0-d: 16×16 reell).

```python
kv_global = 2 * L * H_kv * d_head * T * b_kv
kv_local = 2 * L * H_kv * d_head * min(T, W) * b_kv
state_bytes = L * M * C * 2 * b_state
matrix_state_bytes = L * 16 * 16 * b_state
# BF16 KV = 1024 B/Position; beide FP32 States gesamt = 2048 B.
```

| Kontext | Globale KV T0 | Lokale KV T1 | A0/D0/D1/M0/M0-d: lokale KV + State |
|---:|---:|---:|---:|
| 512 | 512 KiB | 32 KiB | 34 KiB |
| 2048 | 2 MiB | 32 KiB | 34 KiB |
| 8192 | 8 MiB | 32 KiB | 34 KiB |

Das ist nur die rechnerische persistente Speicherbelegung ohne weitere Buffers. Bei FP32-KV verdoppelt sich die KV-Komponente. Tatsächlich allokierte und reservierte Bytes, Gewichte, Projektionen, Workspaces, Trainingstensoren und temporäre States messen und getrennt ausweisen. Im Training können materialisierte States [B,T,M,C,2] erheblichen Speicher benötigen. Chunk-Scan erst nach Korrektheit testen. Nicht behaupten, dass 60× weniger berechneter Kontextspeicher bei 2048 automatisch 60× schnellere Inferenz erzeugt.

### 7.4 Messgrößen

| Kennzahl | Protokoll |
|---|---|
| Retrieval | Exact Match pro Distanz/Paarbelastung, gepaarte Differenz, Seed-Streuung; vollständige Kurven und K90/K50 bei Länge 512, E1 gesondert |
| State-Diagnostik | Write-/State-Norm, Gate-Sättigung, M0/M0-d Key-Gram-Matrix: Off-Diagonal-RMS und Crosstalk/Signal nach 2.5; D0-L/D1-L-P1/P2/L16-L Filterantwort/Kondition, Cross-Candidate/Gain nach 2.4a/2.4b; Write-, State-, Readout-/Residual-Normen und Target-/Kandidaten-/Rest-Interferenz getrennt nach Permutation, Split, N und Distraktor-Lag; Spacing-Kurve und tatsächliche Near-Write-Strata nach 2.4c/4.2b |
| Training | Loss pro Query, Positionen/s, Queries/s, Wall Time, Updates, trainierte Parameter und Tokens/Events |
| Prefill / Decode | Batch 1 und 4, Längen 512/2048/8192, fester Ausgabeumfang, p50/p95 Zeit, mindestens 5 Warmups + 20 Messungen, bei Stress ggf. kleiner klar genannter Umfang |
| Speicher | Persistent context, KV und State separat; CUDA allocated/reserved, Peak, ggf. Unified-Memory-Prozesswerte getrennt |
| Hardwareverkehr | Verfügbare DRAM-/L2-Counter getrennt vom Standard-Latenzbenchmark; bei fehlender Verfügbarkeit N/A statt Schätzung |
| Energie | Nur wenn verlässliche Leistungsdaten verfügbar; integral über Laufzeit, J/korrekter Antwort und Messgrenze angeben |

CUDA-Events oder synchronisierte Wall-Time-Messung verwenden, Compiler-/Warmup-Zeit getrennt. Profiler selbst kann Timing verändern. Naive Scan-Referenz nicht gegen optimierten Transformer als endgültigen Laufzeitvergleich verwenden. Trainings- und Inferenzmetriken getrennt betrachten.

---

## 8. Entscheidungen und Run-Report

| Gate | Erforderlich | Bei Nichterfüllung |
|---|---|---|
| G0 | T0/T1, Datengenerator, Preflight und Leckagekontrolle funktionieren. | Infrastruktur oder Daten korrigieren. |
| G1 | State-/Scan-Parität, FP32-Zerfall, Commit/Reset und Gradienten korrekt. | Keine Performance-Interpretation; zuerst Referenz reparieren. |
| G2a | Pro Arm: T0 löst bei 512, T1 fern liegt auf Zufallsniveau; sieben A-K-Varianten bzw. zehn A-T-Konfigurationen inkl. D0-L/D1-L-P1/P2/L16-L mit geplantem 4M- oder gemeinsamem 10M-Budget geprüft. | Baseline/Training prüfen; bei D0/D1-Floor State-/Binding-/Decay-Kontrollen und Crosstalk auswerten, kein H2-Urteil. |
| G2b | H1, H2-K, H2-T-seen/holdout bei 512 nach gepaarten Kriterien; D0-L und D1-L mit Ridge, für D1-L beide Permutationen im Zeitarm; T0 und verpflichtendes L16-L je Split, Cross-Candidate-/Gain-Diagnose, AT-Spacing und AT-RandomNear (sekundär), getrennte Kurven und H-Bind/H-Decay/H2a. | Negativ- oder Unentschieden-Befund explizit, weitere Architekturänderungen nur als neue Kontrollen. |
| G2-E | E1 separat bei 2048/8192, bekannte vs. neue Lags, gleiche Paarzahl. | Extrapolationsgrenze berichten; H1/H2 nicht rückwirkend ändern. |
| G2c | Binding-/Overwrite-Diagnostik, Signal auf Roh-Token-Aufgabe einordnen. | Binding/Write-Mechanismus reparieren; G2a separat dokumentiert lassen. |

**Run-Report-Schema (Beispiel A-K, alle Werte ausstehend; eigener Run je Aufgabenarm):**

```yaml
run_id: D1_AK_s11_v011
load_policy: full_load # A-K Primärzellen; sequence_load sekundär
load_at_query_counts: null # je gewertete Query
precision_status: null # reached / not_reached (7.1)
git_commit: "<hash>"
dataset_manifest: "<hash>"
seed: 11
stage: A
task: A-K
variant: D1
frequency_permutation_seed: 314159
write_formula: multiplicative_tanh_product
read_formula: tied_key_hadamard_before_projection
phase_alignment: false # legacy plain phase only, never together with ridge
lag_decoder: none # D0-L/D1-L/L16-L: shared_ridge_rule
legendre_order: null # L16-L: 16
legendre_window: null # L16-L: 512
legendre_payload_channels: null # L16-L: 16
phase_permutation_factor: P1
phase_permutation_indices: [10,15,9,12,3,4,14,2,6,13,5,8,11,1,0,7]
lag_ridge_lambda: null
lag_condition_number: null
lag_response_metrics: null
cross_candidate_matrix_seen: null
cross_candidate_matrix_holdout: null
cross_candidate_median: null
cross_candidate_max: null
spacing_curve_s1_to_64: null # algebra, ratios per target/side, gain
spacing_manifest_hash: null # AT-Spacing only, separate from AT2
spacing_eval_by_s_offset_side: null # counts, accuracy, paired CI, target gain
spacing_distance_to_nearest_train_offset: null # query and competing lag, nearest train offset / distance
spacing_distance_to_primary_holdout: null # descriptive, not train distance
spacing_within_model_delta_vs_s32: null # s8/16 minus s32; accuracy pp, NLL, interference, all / anchor only
spacing_between_model_delta_of_deltas: null # D1-L P1/P2 vs L16-L; descriptive, within-cell pairing
random_nearest_write_bins: null # AT-RandomNear, 1-4 / 5-16 / >16 / NA; by N/seed/split/lag/model
random_nearest_write_side: null
random_nearest_write_paired_interference: null
write_norm_target: null
write_norm_candidates: null
state_norm_pre_read: null
read_norm_post_lag: null
read_norm_post_projection: null
residual_norm: null
empirical_target_gain: null
empirical_candidate_interference_ratio: null
empirical_other_interference_ratio: null
legendre_paired_delta_pp: null # secondary
paired_permutation_contrast_pp: null # A-T summary
public_offsets: null # A-T: train [128,160,192,224], holdout [144,176,208]
offset_split: null # A-T: seen / holdout
heldout_manifest_hash: null
feature_interface: direct_shared_key_value
decay: fixed_logspaced
parameters_total: null
parameters_active: null
state_bytes_expected: null
state_bytes_measured: null
write_rms_norm: null
state_rms_norm: null
key_gram_offdiag_rms: null
readout_crosstalk_signal_rms: null
train_positions: null
train_queries: null
optimizer_updates: null
positions_per_s: null
train_wall_s: null
validation_query_nll: null
test:
  test_group: A2_H2_K # A-T: AT2_seen / AT2_holdout, D1-L vs D0-L primary, N2/4, both P1/P2
  train_context: 512
  context: 512
  pairs: 4
  lag_bin: "128-255"
  independent_sequences: null
  queries: null
  exact_match: null
  compared_to: D0
  paired_delta_pp: null
  ci95_lower_pp: null
  ci95_upper_pp: null
  simultaneous_ci98_333_lower_pp: null
  simultaneous_ci98_333_upper_pp: null
  discordant_pairs: null
capacity_curve:
  context: 512
  lag_bin: "128-255"
  tested_pair_counts: [1, 2, 4, 8, 16, 32, 64, 128]
  exact_match: null  # je Paarzahl als Liste / CSV ausgeben
  k90: null
  k50: null
  floor_ceiling_flag: null
extrapolation:
  frozen_checkpoint: null
  test_group: null  # A3-L, A3-D, A4-L, A4-D
  exact_match: null
  delta_vs_matched_512_pp: null
performance:
  persistent_context_bytes: null
  kv_bytes: null
  state_bytes: null
  peak_allocated_bytes: null
  prefill_ms_p50: null
  decode_ms_p50: null
  decode_ms_p95: null
decision: pending
notes: ""
```

null bedeutet nicht gemessen und darf nicht als Nullwert ausgewertet werden. Fehlgeschlagene Läufe ebenfalls protokollieren. Rohdaten je Query und Sequenz-ID für gepaarte Statistiken speichern; comparison.csv enthält eine Zeile pro Run/Benchmark-Konfiguration. Ergebnisse nicht ausschließlich über die erfolgreichsten Seeds zusammenfassen.

---

## 9. Spätere Experimente und Forschungszweige (nicht freigegeben)

Die folgende Roadmap bewahrt die weiterführenden Architekturideen, ist aber **kein aktueller Coding- oder Trainingsauftrag**. Freigabe erst nach bestandenem oder klar ausgewertetem G2 und einer neuen Budgetentscheidung.

### G2-Joint – Gemeinsame Inhalts- und Zeitadressierung (nach G2, neuer Versuchsentscheid)

A-K und A-T beantworten unterschiedliche Fragen auf getrennten Checkpoints und beweisen kein gemeinsames flexibles Gedächtnis. In einer späteren Stufe soll derselbe Zustand mehrere Werte pro Key über die Zeit speichern und die richtigen Werte über den Key *und* Zeitkontext abrufen. Eine exakte globale Lag-Abfrage identifiziert bei höchstens einem Write pro Position bereits den Value; ein zusätzliches Key-Feld wäre dann redundant. Daher echte zweidimensionale Aufgabe: zwei oder mehr Keys werden in jedem von zwei oder mehr öffentlich definierten Zeitfenstern mit unabhängig gezogenen Values geschrieben. Genau ein Write je (Key, Zeitfenster), Reihenfolge/Position innerhalb des Fensters randomisiert. Query enthält Key und Zeitfenster (öffentliche Lag-Intervallgrenzen), nicht exakte Write-Position. Mehrere Kandidaten teilen Key bzw. Fenster, weder Key allein noch Zeit allein reicht.

Möglicher analytischer Startpunkt: Ridge-Read für einen Zielbereich D aus derselben Basis mit b_D=sum_{d∈D}b(d) (oder vorab fixiertem Mittel; danach dieselbe RMS-Normierung), dann wie bisher tied-key Unbinding vor Rank-32-Read. Vergleich gegen Key-only / Time-only, Abfrageinterventionen bei gleicher History für beide Felder, T0 mit identischen öffentlichen Features, state-bytematched VSA-, Matrix-/PAM-/SAM-, Legendre- und geeignete Echo-/SSM-Kontrollen. Alle dynamischen Bytes (auch zusätzliche zeit-/keyabhängige States) zählen; neue Zielbereiche/Spacing und unabhängige Fälle vorab fixieren. H-Joint ist erst zu präregistrieren und zu budgetieren; kein freigegebener Coding-/Trainingsauftrag. Nur bei tatsächlich gemeinsamer Selektion folgt ein Multi-Hop-/Latent-Iteration-Test (G4). Diese Kombination bleibt eine Forschungsfrage, nicht behauptet neu: zeitlich strukturierte Bindungen sind auch in VSA/HDC untersucht worden.

### G2-Clifford – Geometrische Algebra im latenten Zustand

**Plan v0.12 – möglicher Zusatz, nicht freigegeben, neuer Entscheid nach G2.** Dieser Status gilt für C0–C5 einschließlich aller vorgeschlagenen Tests, Schwellen und Budgets. Der G0–G2-Pilot behält seine 17 Konfigurationen, Daten, Schwellen, Statistikfamilie und Manifeste einschließlich der eingefrorenen v0.10-Namensräume. Für das Screening gelten die vollen Updates aus Abschnitt 6 mit 68.030.464 bzw. 170.041.344 Positionen. Der Vorschlag setzt einen eigenen Versuchsentscheid mit neuen Manifesten und gesondertem Budget voraus. Literaturstand des Entwurfs vom 18. Dezember 2026.

**Forschungsfrage.** Kann strukturierte Multiplikation in einer kleinen assoziativen Algebra die Bindung und den Abruf von Relationen sowie die Komposition von Operationen innerhalb eines festen latenten Gedächtnisses verbessern? Gibt es einen Vorteil gegenüber gleich großen reellen gekoppelten States, nicht lediglich gegenüber diagonalen Baselines? Dient die Algebra als nützlicher induktiver Bias für wenige Parameter und/oder besseres Lernen pro Rechenzeit? Kein Anspruch, dass ATG, Primzahlen, Plasma oder die Physik bereits ein Sprachmodellprinzip beweisen.

#### C0 – Forschungsstand und tatsächliche Neuheitsgrenze

| Literatur | Bereits vorhanden | Konsequenz für SLRN |
|---|---|---|
| Aerts, Czachor, De Moor 2009 [28] | Geometrisches HRR: Binding durch geometrisches Produkt und Superposition, Matrixdarstellung derselben Algebra. | Clifford-Binding ist keine neue Grundidee. |
| Parcollet et al. 2018 [29]; Tay et al. 2019 [30] | Quaternion-RNN/QLSTM und Quaternion-Transformer; Autoren berichten Parameterreduktion (bis 3,3-fach bzw. 75 %) auf ihren Aufgaben. | Hamilton-Produkt als Parameter-Sharing; keine automatische Trainings-, State- oder Inferenzersparnis bei unserem Modell. |
| Brandstetter et al. 2022/23 [31]; GCAN [32]; GATr [33] | Clifford-Layer/Fourier-Operatoren für PDEs, u. a. Maxwell und Navier-Stokes; geometrisch äquivariante Netze für physikalische Daten. | Mathematisch reale Verbindung zur Feldphysik. Textlatents haben aber keine nachgewiesene räumliche Symmetrie; die Ergebnisse sind nicht auf Sprachmodelle übertragbar. |
| Huy & Hirst, Versor (2026) [34] | Geometrische Sequenzarchitektur in Cl(4,1), u. a. rekursives Rotorprodukt und geometrische Attention. | Direkt nahe Alternative zur geometrischen latenten Dynamik, aber Rotorakkumulator nicht identisch mit additiver, schlüsseladressierbarer SLRN-Superposition. Autorenbenchmarks nicht ungeprüft als vergleichbare LM- oder GPU-Ergebnisse übernehmen. |
| Ozcáriz Arraiza, Geometric Versor Memory (2026, Preprint) [35] | Multivektor-State, geometrisches Bind/Unbind und Editing, Ordnungsdarstellung. Autoren berichten auch geringe/sublineare Kapazität durch Crosstalk. | Besonders nahe zum geplanten Memory; exakte Inversion eines Bindings garantiert keine Mehrfach-Recall-Kapazität. Exact deletion bei bekannter alter Contribution ist nicht blindes keyselektives Overwrite. |
| Jia, NC-SSM / SO(3)-SSM / Cayley-SSM (2026, Preprint) [36] | Normerhaltende nichtkommutative Zustandsübergänge und Gruppentracking. | Vergleich gegen generische reelle nichtkommutative Übergänge zwingend; Q8-Tracking selbst ist nicht neu. |
| Shikder et al., HyperSSM (Nov. 2026, Preprint) [37] | Darstellungstheorie linearer rekurrenter Gedächtnisse; reelle, komplexe und quaternionische Blöcke, Gruppentracking unter Längenextrapolation. | Unmittelbarste SSM-Vorarbeit. Quaternion-SSM, Nichtkommutativität und Gruppen-Längenextrapolation allein sind keine Neuheitsmerkmale. |
| Mamba-3 Quaternion States, Issue `#959` [38] | Community-Diskussion/Prototyp zu 4D-Zuständen und Gruppentracking. | Relevant für Implementierung/Benchmarks, kein Nachweis eines offiziell integrierten, ausgereiften Mamba-Features. |

Der Entwurf stützt sich bei [36, 37] auf die Abstracts. Volltext, Code, Benchmarks und Reproduzierbarkeit müssen vor einer externen Neuheitsbehauptung weiter geprüft werden. Keine der obigen Arbeiten wurde hier trainiert oder reproduziert. Vor jeder Publikationsbehauptung zusätzlich Originalmethoden und neuere Literatur prüfen. Der derzeit offene **SLRN-spezifische** Beitrag wäre eine faire Untersuchung *der Kombination* aus invertierbarem Binding, kontinuierlich aktualisiertem gedämpftem State, gezieltem Key-/Lag-Read und nichtkommutativer Transformationsdynamik, bei gleichem State-Budget und in einem kleinen lokalen Hybrid. Auch dafür ist Neuheit nicht erwiesen. Eine Analogie zu Plasma liefert ohne überprüfbare Gleichung keine technische Spezifikation.

#### C1 – Mathematische Einbettung: von komplexen Moden zu Quaternionen

Für die reelle Clifford-Algebra Cl(p,q) übernehmen wir die Konvention e_i²=+1 für p und −1 für q Generatoren, e_i e_j=−e_j e_i für i≠j. n=p+q Generatoren ergeben 2^n reelle Koeffizienten (Blades). Das geometrische Produkt zweier Vektoren zerfällt in Skalarprodukt plus äußeres Produkt. Reversion kehrt die Reihenfolge der Generatoren um; für ein Blade vom Grad r entsteht das Vorzeichen (−1)^[r(r−1)/2].

- Cl⁺(2,0) ≅ C mit I=e₁e₂, I²=−1. exp(I θ) = cos θ + I sin θ. **D1 ist bezüglich seines linearen State-Updates bereits ein Spezialfall der geraden Clifford-Algebra**, durch Linksmultiplikation, nicht durch Konjugation R S R⁻¹ (letztere wäre innerhalb C trivial). Die bestehende Hadamard-Bindung bleibt dabei unverändert; erst die neue Bind-Abbildung verwendet das geometrische Produkt.
- Cl⁺(3,0) ≅ H, Basis (1,i,j,k) mit i=e₁e₂, j=e₁e₃, k=−e₂e₃. Dann i²=j²=k²=−1, ij=k, ji=−k. Bei Einheitsquaternionen ist die Reversion (Konjugation) die Inverse. Das ist zunächst ein 4D-Block pro Kanal, keine Behauptung über Raumrichtungen realer Texte.
- Cl(3,0) ist die volle 8D-Algebra. Beliebige Multivektoren sind nicht automatisch invertierbar, und Reversion ist nicht generell die Inverse. Nur gerade Produkte erhalten die Parität und nutzen nicht die volle Kopplung; zusätzliche Grade ohne getestete Aufgabe würden lediglich Kanäle umverteilen.
- Cl(4,1) (CGA, [34]) hat bereits 32 reale Komponenten je Multivektor; die Signatur ist nicht positiv definit. Normstabilität eines Einheitquaternions lässt sich nicht ohne Beweis auf beliebige CGA-Rotoren in der euklidischen Koeffizientennorm übertragen.

| Zustand (pro Block, FP32) | Modi | Kanäle/Modus | Koeffizienten/Kanal | Dynamische Bytes |
|---|---:|---:|---:|---:|
| D0/D1 bzw. C2 (Cl⁺(2,0)) | 16 | 8 | 2 | 1024 |
| Q4 (Cl⁺(3,0)) | 16 | 4 | 4 | 1024 |
| G8 (volle Cl(3,0), nur später) | 16 | 2 | 8 | 1024 |
| CGA (nur denkbarer späterer Budgetpunkt) | 8 | 1 | 32 | 1024 |
| M0-d / L16-L (bestehende Referenzen) | 16 | 16 | 1 | 1024 |

Der CGA-Punkt ändert die Modenzahl und ist kein isolierender Vergleich. Niemals 256 Multivektoren mit 256 reellen Koordinaten gleichsetzen. Mehrdimensionale algebraische Produkte tauschen unabhängige Kanäle gegen strukturierte Interaktionen.

Für Q4 definieren wir bei festen Zerfällen und Rotation:

```text
r_j = cos(theta_j) + i sin(theta_j)       # Einheitsquaternion, Achse i fest
S_t[j,c] = a_j * (r_j S_(t-1)[j,c]) + w_t[j,c]
S_t[j,c] = sum_{d>=0} a_j^d r_j^d w_(t-d)[j,c]
```

Der Schritt ist eine lineare reelle 4×4-Transformation. Für q=z1+z2*j mit z1,z2∈C_i ist die Linksmultiplikation mit exp(iθ) genau diag(R(θ), R(θ)). Jede feste unitäre Quaternion-Linksmultiplikation lässt sich durch einen festen orthogonalen Basiswechsel in zwei gleichwinklige reelle 2D-Rotationen zerlegen. **Eine feste Quaternion-Rotation allein erweitert die Übergangsklasse gegenüber passend angeordneten komplexen Blöcken nicht.** Der neue Bias steckt im Produkt-Binding und später in wechselnden Achsen. Selbst dann existiert eine exakte reelle Matrixdarstellung; die Hypothese ist Struktur/Parameter/Lernaufwand, nicht ein prinzipieller Ausschluss reeller Modelle.

#### C2 – Kontrolliertes Produkt-Binding (CG-K, erster trainierbarer Clifford-Arm)

**Nur nach G2:** dieselbe A-K-Task (getrennte identische Key-/Value-/Query-Features; State-Update nach kausaler lokaler Verarbeitung wie im bestehenden Design), 2 Blöcke, d_model=256, W=32, K=1, Ränge 32, FP32-State, 16 Gates, 256 reale State-Koordinaten. Dieselben Datenregeln, Kapazitätsstufen, festen a_j und P1/P2 aus Abschnitt 2.3/2.4a; kein Lag-Feature, kein Ziel-Lag im Read. Modelle C2-0, C2-θ, Q4-0, Q4-θ sind die vier neuen Kernkonfigurationen (0 heißt r=1, nicht a=1). Initiale Vergleichsgröße P1, P2 als späterer fester Robustheitsfaktor bei Rotation, nicht als Hyperparameterwahl.

**Exakte neue Write-/Read-Formel, keine Blackbox:**

```python
# A-K: dieselben k_f/v_f/q_f; exakt dieselben FP32-Matrixformen,
# RMSNorm, tanh, Rang 32, Initialisierungsregeln wie 2.4.
# d_alg=2 (C2) oder 4 (Q4); C=256/(16*d_alg)
raw_k = tanh(U_k2(U_k1(rmsnorm_fixed(k_f)))).reshape(B,16,C,d_alg)
raw_v = tanh(U_v2(U_v1(rmsnorm_fixed(v_f)))).reshape(B,16,C,d_alg)
# g ist komplexes oder Hamilton-Produkt in kanonischer Basis.
# safe_unit pro Kanal: x/||x||_2 für ||x||>=1e-6,
# sonst kanonische Einheit e0=(1,0,...); fallback-Anteil/Gradienten loggen.
k = safe_unit(raw_k)
v = raw_v / sqrt(256)  # Gesamt-Frobeniusnorm <=1, kein eigener normierter Key-Scale
w = write_allowed * g(v, k)  # KEY RECHTS, VALUE LINKS
S = a * g(r, S_prev) + w     # ROTOR LINKS (a und r pro Modus)
# r=1 bei Nullphasen-Kontrolle; Update auch für gültige Filler/Query.
# Padding überspringt Update; Reset=0. Maskiertes Write bei Nicht-WRITE=0.

raw_q = tanh(U_k2(U_k1(rmsnorm_fixed(q_f)))).reshape(B,16,C,d_alg)
q = safe_unit(raw_q)         # dieselben U_k-Matrizen, keine eigene Query-Projektion
matched = g(S, conjugate(q)) # RECHTS mit echter Inverse des Unit-Keys
gate = softmax(W_gate(concat(rmsnorm_fixed(q_f), ell_zero)), dim=-1)
read = W_read_b(W_read_a(flatten(gate[...,None,None] * matched)))
# Query-Mask, Residual, FFN, Backbone, Trainingsloss wie 2.4
```

Quaternion-Produkt in Koordinaten: (s,x)(t,y)=(st−x·y, s y+t x+x×y), x,y∈R³. Komplexes Produkt analog mit Real-/Imaginärpaar. Konjugation negiert alle imaginären Koordinaten. Unit-Keys sind exakt invertierbar in exakter Arithmetik, daher keine instabile Division durch einzelne Key-Komponenten. Die Rechtsbindung ist wichtig: Linksmultiplikation mit r kommutiert als Operator mit Rechtsmultiplikation durch k, weil das Produkt assoziativ ist (r(vk)=(rv)k); einzelne Quaternionen müssen dafür keineswegs kommutieren.

Ein isolierter Write für q=k und Lag d liefert vor Gate/Read exakt a_j^d r_j^d v. Unit-Key-Binding erhält die Write-Norm und ermöglicht verlustfreies Unbinding dieses isolierten Beitrags bis auf bekannte Dämpfung/Rotation und numerische Fehler. Für falschen Key k' verbleibt ein Fremdprodukt k' conj(q) und falsche Beiträge addieren sich. Die Summe vieler Writes ist **nicht** exakt invertierbar; insbesondere bleibt ohne öffentlichen Lag die Phase r_j^d unbekannt. Die Ersetzung des Hadamard-Produkts beseitigt das frühere Amplitudenproblem der Einzelwrite-Korrelation, nicht zwingend das Kapazitätsproblem. Keine zusätzliche Skalierung durch 1/||State||, die die Beitragslinearität zerstört.

**Faire Kontrollen und Hypothesen:**

- D0, D1, A0, M0-d (sowie M0/T0/T1 soweit für Kapazitäts- und Qualitätspareto nötig) auf identischen neuen Fällen mit gleichem Trainingsbudget. Alte Checkpoints nur dann wiederverwenden, wenn Split, Daten/Seed, Budget und Code-Protokoll wirklich kompatibel sind; sonst Vergleich neu trainieren. Bestehende Pilot-Schwellen nicht auf neue Hypothesen umdeuten. C2 vs. Q4 ist der saubere Produktfamilienvergleich, D0 vs. C2 schließt Änderung der Key-Normierung ein. Key-Freiheitsgrade: 128 Einheitskreise=128 lokale Freiheitsgrade vs. 64 Einheitsquaternionen=192; identische 256 Rohkoordinaten bedeuten nicht identische effektive Key-Dimension. Parameter und FLOPs einzeln abgleichen; zusätzlich Nullphasen-Vergleich real-orthogonaler Key-Lift (4D) mit gleichen Projektionsinputs, zuvor exakt definieren. Eine implementierte reelle 4×4-Repräsentation des Hamilton-Produkts ist **Parity-Kontrolle**, kein wissenschaftlich unabhängiges Konkurrenzmodell.
- H-CBind (primär): Q4-0−C2-0, gleichgewichtete A-K-Accuracy bei N=4/16, Kontext 512. Kein garantiert positives Vorzeichen; erwarteter möglicher Gewinn durch komponentenübergreifende Bindung, Verlust durch Crosstalk/geringere Zahl unabhängiger Kanäle. N=1 dient als Floor-/Inversionsdiagnostik, N=2,8,32,64,128 und vollständige Kapazitätskurve des bestehenden A-K als deskriptive Größen. C2-0−D0 und Q4-0−M0-d als wichtige praktische Vergleichseffekte, nicht dieselbe Hypothese.
- H-CPhase (sekundär): Q4-θ−Q4-0 und C2-θ−C2-0. Bei reinem Key-Recall ohne Lag kein positiver Prior; fixed-axis Phasen sind paarweise identisch. Interaktion der Kontraste Q4−C2 zwischen 0 und θ berichten, nicht selektiv die beste Phase auswählen.
- Positive Kapazitätsbehauptung benötigt Bestätigung über ≥3 gepaarte Seeds, frische gehaltene Fälle, gemeinsam gewählte Schrittbudgets; zunächst ≥2000 Fälle je primärer Zelle, bei breitem Intervall vorab definierte Erweiterung unabhängig von Effektrichtung. Vorschlag praktische Mindesteffektgröße +3 Prozentpunkte beim gepoolten Primäreffekt, gepaarter 95%-KI-Unterrand >0 und Punktschätzer ≥3 pp; soll die Größe selbst abgesichert werden, Unterrand ≥3 pp. Separates Äquivalenzband ±2 pp, nur beanspruchen wenn gesamtes dafür vorab gewähltes KI darin liegt. Variationen und Regime unabhängig vom bisherigen H2-Holm-Test; genau die neu präregistrierten simultanen Primäreffekte korrigieren (z. B. Holm), keine nachträgliche Auswahl aus Kapazitätszellen.
- Diagnose: tatsächliche Normen von v, w, State und Read; Key-Inversion, Amplituden und Winkelverteilung; Pairwise-Key-Crosstalk pro Modus (Verteilung von Re(k1 conj(k2)) und dekodierter falscher Value), tatsächliche Zerfalls-/Phasenbeiträge, Accuracy nach Lag und Last. Falls D0 vs. C2 nur Normierung misst: amplitude-gematchte Zusatzkontrolle mit vorab kalibrierter, anschließend fester Skalierung (nur Train/Validation), getrennt ausweisen. Keine Überlegenheitsaussage auf einem gemeinsamen Floor oder ohne funktionierende T0/T1-Sanity.
- CG-K hat **keine verpflichtende neue A-T-Trainingsmatrix**. Wenn anschließend Zeitadressierung geprüft wird (CG-T), gleiche bekannte feste Achse i und derselbe Ridge-Decoder aus 2.4a: Links mit conj(c_j)∈C_i multiplizieren, rechts mit conj(q) unbinden, gleiche RMS-Normierung, keine doppelte Kompensation. Dies wirkt identisch auf beide komplexen Teilpaare. Tiefe, State-Bytes, Zeitaufgaben, P1/P2, L16-L, Spacing-Diagnostik und öffentliche Lags gematcht. Ohne unabhängige Key-/Time-Kandidaten bleibt die eigentliche Mehrfachadressierung offen (G2-Joint).

#### C3 – Nichtkommutative latente Dynamik (CG-Order, unabhängig vom Retrieval)

Die zweite Erweiterung betrifft die *Rechnung* zwischen Ereignissen statt nur Binding. Ersetze den festen Rotor durch einen inputabhängigen Einheitsquaternion r_t,j. Die kumulierte Linkstransformation ist r_t r_(t−1)…r_s; bei unterschiedlichen Achsen kann die Reihenfolge entscheidend werden. Norm des homogenen Teils bleibt a_j pro Schritt, solange r_t unitär ist; additives Gedächtnis kann dennoch anwachsen (||S_t|| ≤ Σ_d a_j^d ||w_(t−d)||). Bei festem a_j<1 ergibt sich für ||w||≤1 pro Modus die Schranke 1/(1−a_j), keine generelle praktisch kleine Norm. Kein Schritt normalisiert den gesamten additiven State. Dies ist ein diskretes dynamisches System; es kann als Diskretisierung einer dissipativen Rotationsdynamik interpretiert werden, ohne daraus Plasma- oder physikalisches Reasoning abzuleiten.

**Achtung:** Bei wechselnder Achse bestimmt der Lag allein nicht mehr den kumulierten Rotor. Kein exp(−i Δθ)-Oracle mit echter Historie einsetzen. Historien-Tracker, Prefix-Rotoren, zusätzliche States oder Caches zählen vollständig als dynamische Bytes. Deshalb CG-T (fest) und CG-Order (dynamisch) getrennt.

**CG-Order-0: analytische Sanity, kein trainiertes SLRN und keine Neuheitsmessung.** Das Quaternionengruppenspiel Q8 mit Elementen {±1, ±i, ±j, ±k} und Start S=1. Eingabetoken i,j (einschließlich definierter inverser/Reset-Tokens, separat). Übergang S←g(token)S, keine additiven Writes, a=1. Beispiel: Folge i gefolgt von j ergibt ji=−k; umgekehrte Folge ergibt ij=k. Offline Ziel via exakter Integer-Gruppentabelle. Prüfe alle 8×8 Produkte, Assoziativität für 8³ Tripel, sämtliche Sequenzen bis Länge 8 und lange balancierte Zufallsfolgen. Dieser exakte 16-B-State funktioniert konstruktionsbedingt und ist **keine** gelernte Lösung.

**CG-Order-1: Lernprobe.** Trainiere dieselbe Aufgabe mit unbekannten Generatorübergängen, nur Token/Endgruppenklasse als Trainingseingabe/Ziel, ohne bekannte Q8-Transitionen zu initialisieren. Reset auf 1, keine lokale Attention, kein FFN/Read zwischen den Symbolen, kein additives Write, lineares 8-Klassen-Readout am Ende, keine extra State-Zähler. Jede Sequenz unabhängig. Gemeinsame Länge 8–32, Test innerhalb dieses Bereichs, danach separat 64/128/256/512; balancierte Klassen, neue Sequenzen, gespiegelte Kontrastpaare mit **identischer Längen- und Symbolhäufigkeit** aber verschiedenen Zielklassen (bei inversen Symbolen gleiche Häufigkeiten pro Token). Identität/Reset-Fixtures separat, keine Resets in den gleichhäufigen Kontrastpaaren. Vermeide Shortcuts über Länge, Counts oder Position. Learned transitions nur tokenabhängig, nicht zeit- oder historyabhängig; normstabile feste Formel r=safe_unit(raw_token_quaternion) mit Initialisierung nahe Identität (nicht exakt gleich, keine Zielinformationen); für Einheit komplex analog. State 4×FP32=16 B pro Stream bei allen einfachen Gruppenmodellen:

| Modell | Übergang | Fairness/Zweck |
|---|---|---|
| Ord-C2×2 | zwei unabhängig gelernte komplexe Unit-Phasen, Start (1,1) | Gleich viele reelle State-Koeffizienten; lineare multiplikative Übergänge kommutieren. |
| Ord-Q4 | gelernte unitäre Quaternion-Linksmultiplikation | Nichtkommutativer 4D-Übergang; 4 Rohparameter je Token, 3 Freiheitsgrade. |
| Ord-SO4 | gelernter reeller 4×4 orthogonaler Übergang, Cayley(A)=(I−A)⁻¹(I+A) mit A schiefsymmetrisch, 6 Parameter/Token, nahe Identität | Nichtkommutative reelle Referenz, nicht nur diagonale Baseline; endlicher Cayley-Chart schließt Eigenwert −1 aus, bei Bedarf vorab festgelegtes Matrix-Exp als separate Kontrollkonfiguration. |
| Ord-RealQ | exakte reelle 4×4 Darstellung derselben Ord-Q4-Gewichte | Numerische Parity, keine unabhängige Kapazitätsbaseline. |

Identische Fälle, Optimizer, Updates, normierte Startnormen (Ord-C2×2 ggf. beide Startkomplexwerte 1/√2), identischer Readout und gleiche Startfeatures; tatsächliche kleine Parameterdifferenz offenlegen. Ord-SO4 ist der state-gematchte stärkere reelle Vergleich, nicht exakt parameteridentisch; eine parameterbudgetierte reelle Skew-Generator-Basis mit drei festen unabhängigen 4×4-Generatoren kann separat kontrollieren, vorher konkrete Matrizen fixieren. HyperSSM und NC-SSM [36,37] sind verpflichtende nahe Referenzen vor Neuheitsclaim, möglichst reproduzierbare Autoren-Setups (eigene Ergebnisse klar von Literatur trennen).

Auf identisch-häufigen Kontrastpaaren müssen reine kommutative, tokenabhängige Multiplikationsmodelle mit festem Start denselben Endstate erzeugen. Das ist ein eingeschränkter algebraischer Unmöglichkeitsbefund, **kein** Beweis gegen alle diagonalen SSMs (mit additiven Writes, zeitabhängigen Transitionen, Stacking, nonlinearer Dynamik bzw. Attention). H-COrder erwartet Q4 > Ord-C2×2; das reproduziert bekannte Theorie, reicht nicht für SLRN-Neuheit. Gegen Ord-SO4 keine zwingend positive Vorhersage, entscheidend Qualität, Längenextrapolation, Stabilität, Parameter und Zeit. Erfolgskriterium als vorgeschlagener Funktionsgate: ≥99 % gehaltene Accuracy inkl. Kontrastpaare innerhalb Train-Längen, danach ≥99 % bis Länge 256, Klassenbalance und Kontrastpaar-Accuracy (beide korrekt) separat, ≥3 gepaarte Seeds; bei Nichterreichen Fehleranalyse, kein automatisches größeres Training. Bei FP32-Rotation zusätzlich Drift gegen FP64 loggen. Kein Rückschluss von exakt konstruierbarem Q8 auf schwierige natürliche Reasoning-Tasks.

#### C4 – Kombinierte Transformations- und Memory-Probe (CG-Joint, nur nach C2/C3)

Vorgeschlagener Schritt in Richtung echtem latentem Rechnen, nicht bloß Gruppenklassifikation: WRITE(k,v) speichert eine diskrete Gruppengröße v∈Q8. Eingaben OP(i), OP(j) und inverse Operationen wirken auf **alle bisher geschriebenen Values** (left action) und nicht auf die Keys. QUERY(k) muss den durch die seit *diesem* Write aufgetretenen Operationen in korrekter Reihenfolge transformierten Value liefern. Zwischen Writes entstehen daher unterschiedliche relevante Operationssuffixe. Generator: eindeutige Keys, N=1,2,4,8,16, uniforme ursprüngliche Values und Abfragekeys, randomisierte Einfügung, unabhängige gehaltene Fälle. Zunächst ohne Zerfall als isolierende Ablation, dann dieselben a_j wie C2. T0, T1, M0-d (mit gleichem Informationszugang, aber für faire Dynamik explizitem gelerntem nichtkommutativem Update), C2- und Q4-Binding mit inputabhängigem Übergang, sowie gut konditionierte reelle SO4- und Matrix-/Delta-/SSM-Kontrollen. Die 1024-B-Matrixkontrolle benötigt eine genau definierte Transformation der Value-Achse, nicht ungezählte Zusatzstates. Vor Implementierung separat fixieren.

Analytischer Grund, warum die neue Kombination testbar ist: ein Write v k wird durch die nachfolgenden Linkstransformationen zu P_s→t v k (plus Dämpfung); bei richtigem Key hebt Rechtsmultiplikation mit conj(k) die Bindung auf, ohne dass der Decoder P_s→t oder die Historie kennen muss. Die gewünschte Antwort ist gerade P_s→t v, also kein Rückdrehen notwendig. Falsche Key-Beiträge bleiben Crosstalk. Der Q8-Basiscode mit vorgegebenen Operatoren ist eine Funktionsfixture; im Lernexperiment gleiche lernbare Value-/Key-Pfade und Operatorparameter, keine eingebaute Ziellösung bei nur einer Variante. Bei festen analytischen Operatoren als separatem Arm müssen alle geeigneten Kontrollen dieselbe Operationsinformation erhalten.

Notwendige Interventionen: gleiche Historie und zwei verschiedene Querykeys mit unterschiedlichen Sollwerten; gleichem Symbolmultiset entsprechend zwei OP-Reihenfolgen mit unterschiedlichen Sollwerten; ein Teil der Operationen und Writes sicher außerhalb des lokalen kausalen Fensters (Lag>62, vorzugsweise ≥128) und letzte lokale Tokens gleich in Kontrastfällen. Vermeide globalen Operationszähler/aktuellen Gruppenstate als Shortcut: Writes zeitlich zwischen Operatoren streuen, Querys fair über Suffixe. T0 muss zunächst innerhalb 512 funktionieren; danach separate Längenextrapolation. Keine Oracle-Info über Startposition, Ziel-Lag, fehlende Operatoren oder Antwort. Erfolg nur wenn auf echten gemischten Fällen sowohl Key- als auch Reihenfolge-Interventionen korrekt verarbeitet werden und ein praktischer Qualitäts-/Byte-/Latenz-Vorteil gegenüber starken Baselines messbar ist. Kein positives Ergebnis vorwegnehmen; neue H-CJoint, Datengenerator, Hauptlasten und Schwellen erst vor Läufen präregistrieren. Das ist der am stärksten SLRN-spezifische Kandidat, aber auch er muss gegen [28, 35–37] und verwandte VSA-/Gruppen-Modelle abgegrenzt werden.

#### C5 – Numerische Referenz, Etappen und Budget

**G-C0 (CPU-only):** Separates Modul (z. B. `research/clifford/ref.py`), explizite kanonische Quaternion-Multiplikation, reelle Matrizen L(r), R(k), FP64-Referenz und anschließend FP32-PyTorch. Clifford-Testprodukt für volle Algebra ggf. über Bitmasken (Vorzeichen durch Vertauschungszahl plus Signatur bei doppelten Bits); keine automatische Ausweitung des Trainings auf Cl(3,0). Unit-Tests: Einheits- und Basisprodukte; Assoziativität, Konjugation conj(ab)=conj(b)conj(a), unit inverse; Orthogonalität L/R und Link-/Rechtskommutation; feste-i-Rotation identisch zu zwei komplexen Blöcken auch für vollständige additive State-Rekurrenz; isolierter Write beim selben und falschen Key/verschiedenen Lags, Mehrwrite-Crosstalk; Masken, Padding/Reset, keine Query-Writes, keine ungezählte Historie. Primitiven zuerst numerisch gradient-checken inkl. near-zero-Key-Fallback (Schwelle getrennt testen, nicht Differenzierung genau an der unstetigen Grenze), FP32 gegen FP64 vergleichen. Vorgeschlagene Toleranzen: FP64 Einzelprodukt 1e-12, FP32 1e-6 skaliert auf Einheitsinputs; 8192 unitäre Schritte ohne Zerfall, relative Normdrift ≤1e-3 und Vergleich zur FP64-Trajektorie, Fehlergrenze separat präregistrieren. Für allgemeine Grade nicht unterstellen, dass jedes Element eine einfache Inverse besitzt.

**Im Entwurf berichteter Algebracheck vom 18.12.2026 (NumPy FP64, ohne Netzwerk).** 1000 zufällige r,k mit Einheitsnorm und normalverteilte v, RNG default_rng(20261218), Basis (1,i,j,k), naive Hamilton-Formel. Maximaler absoluter Koeffizientenfehler bei r(vk)=(rv)k: 8,88e-16; (vk)conj(k)=v: 1,33e-15; L(r)ᵀL(r)=I: 4,44e-16; Norm v*k: 8,88e-16. Für θ=0,713 (Radiant) Unterschied L(exp(iθ)) vs. diag(R(θ),R(θ)) exakt 0 in diesem Check. ij=k und ji=−k bestätigt. Dies validiert nur die algebraischen Identitäten/Beispielimplementierung, **nicht** den gesamten Unit-Testplan, FP32-Stabilität, gelernte Kapazität oder Leistung.

| Stufe | Lieferumfang / Prüfentscheidung | Vorgeschlagenes zusätzliches Budget, nicht freigegeben |
|---|---|---|
| G-C0 | FP64/FP32-Referenz, Parity, Shapes, Gradient-/Masken-Tests; sonst Stop. | CPU-Minuten bis Stunden, keine GPU-Trainingspositionen |
| G-C1 | CG-K vier neue Modelle, ein Seed; bestehende A-K-Sanity und Kapazitätskurve. 4M Positionen/Modell, gemeinsames Step-up bis 10M, 1M-Checkpoint nur Diagnose. | 16–40M neue Positionen; pro erforderlicher neu zu trainierender baseline +4–10M, P2/Bestätigung separat |
| G-C2 | CG-Order-0 und 1: algebraische Reproduktion und Lernprobe gegen C2×2/SO4, Parity und held-out Längen. | Vorschlag 100k Trainingssequenzen je Modell (Ø20 Positionen ≈2M), 3 Modelle ≈6M Positionen/Seed als erste Obergrenze; eigene Batch-/Step- und Datendefinition |
| G-C3 | Nur bei klaren G-C1/G-C2-Ergebnissen: gepaarte Bestätigung; ggf. CG-T und CG-Joint, mit starken Controls und Kapazitätskurven. | Neues Budget, keine automatische Freigabe |
| G-C4 | Volles Cl(3,0), CGA oder Clifford-gewichtete lineare Projektionen nur mit Bedarf an zusätzlichen Graden/Transformationen und fairer Ablation; danach G3/G4 erwägen. | Neues Budget |

Ein niedriger G-C1-Floor trotz korrektem Einzelwrite bedeutet nicht, dass die Algebra falsch ist, sondern dass die konkrete komprimierende Superposition unter dieser Last zu wenig selektiv ist. Ohne messbaren Mehrwert gegenüber C2/Matrix- bzw. SO4-Kontrollen keine Eskalation auf volle Algebra oder LLM-Training. Q8-Tests allein rechtfertigen nur die separate Fähigkeit zur Komposition. Sind nur CG-K oder nur CG-Order nützlich, kann genau diese Richtung separat weiterverfolgt werden, kein automatisch erfolgreicher CG-Joint.

**Effizienz und Implementierung auf GB10:** zuerst unoptimierte, klar korrekte PyTorch-Referenz in FP32, identische Benchmark-Shapes, dann Realblock- und fused Hamilton-Kernel als getrennte Messung; Code- und Compilerrevision dokumentieren. Eine dichte reelle 4×4-Blockmatrix hat 16 freie Parameter, eine quaternionische Linksmultiplikation vier (bei Unit-Norm drei), aber ihre naive reelle Auswertung besitzt weiterhin 16 skalare Produkte und Additionen mit Vorzeichenstruktur. Algebraische Parameterreduktion gilt nur dort, wo dichte Gewichtsmatrizen wirklich durch solche geteilten Blöcke ersetzt werden; C2/Q4 belassen U/Read und Gates bewusst dicht-niedrigrangig. Die persistenten 1024 B sind exakt gleich, nicht 4× kleiner. Key-/Rotor-/temporäre Aktivierungen, Gradientenspeicher, Scan-/Kernel-Workspace, statische Basis-/Lookup-Daten, Parameterzahl, reale FLOPs, HBM/Unified-Memory-Traffic, Peak-Memory und Latenz getrennt loggen. Für inputabhängige affine Updates x→A_t x+w_t kann ein assoziativer Scan über (A_b A_a, A_b w_a+w_b) genutzt werden; Ordnung der Produkte bei Quaternionen nicht vertauschen. Für A=a L(r) ist die Darstellung kompakt (a,r); Benchmarks gegen seriellen FP32-Schritt und reellen Blockscan. Nicht voraussetzen, dass ein theoretisch kleineres Modell in Tokens/s schneller ist. GB10 exklusiv, kurzer Throughput-Preflight je Variante, Gesamtlaufzeit Σ Tokens_i/r_i; keine von fremden Modellen übertragene Garantie.

**G3/G4 Anschluss:** Falls CG-Joint praktisch überzeugt, weiterer Vergleich auf Sprachdaten und latenten Iterationen mit unveränderten Speicher-/Compute-Kontrollen. Eine denkbare Forschungsfrage ist mehrfache Anwendung eines geteilten, algebraisch strukturierten Operators in einem Block bei unverändertem einmaligem State-Commit, K=1/2/4, mit gleicher Gesamt-Compute- und Parameter-Paretofront. Quaternionische Gewichtsteilung als eigene Ablation (nicht gleichzeitig mit State- und Binding-Wechsel); Nachweis über korrekt gelöste Aufgaben pro Zeit/FLOP und unbekannte Instanzen, nicht über nominelle "effektive Parameter". Analytische Formeln aus trainierten Gewichten sind eine mögliche Interpretationsfrage, keine Voraussetzung für oder Konsequenz aus einem erfolgreichen Trainingslauf. Eine korrekte physikalische Formel lässt sich aus dieser Roadmap nicht ableiten.

### G3 – Kleiner Sprachmodell-Pilot

T0, bester Hybrid, D0/M0/M0-d sowie nahe etablierte rekurrente Baseline vergleichen. Denkbarer Start: d_model=768, 16 Blöcke, GQA 12/4, SwiGLU 2048, Vokabular 16384, ca. 113M Transformer-Parameter, Rang 128, M64/C16, W512. Read-/Write-Projektionen und Gate können bei 16 Blöcken zusätzliche Parameter im Bereich vieler Millionen erzeugen; tatsächliche aktive Parameterzahlen zählen, FFN für kontrollierte Parameterabgleiche anpassen.

Gemeinsamer Tokenizer, dokumentierte Datenrevision, getrennte Dokument-Splits und gleiche Optimierungs-/Datensuchbudgets. 10M/100M Tokens bei 16384 Tokens pro Batch entsprechen grob 610/6104 Updates; das ist Screening, kein Nachweis einer ausgereiften LLM-Skalierung. Eine Loss-Toleranz von +0,10 nats/Token aus v0.1 bedeutet um etwa 10,5 % höhere Perplexity und ist als möglicher deutlicher Qualitätsverlust zu behandeln. Fairer Vergleich der Lernkurven nach Tokens, FLOPs und gemessener Trainingszeit; Exact-Recall und lange Kontexte separat.

#### SIR – Spectral Information Retention

**SIR bei G3 – möglicher Zusatz, nicht freigegeben, neuer Entscheid nach G2.** Die Frage betrifft selbstüberwachtes Lernen ab G3 und mögliche spätere G4-Iterationen. Der überwachte A-K/A-T-Pilot mit festen Zerfallsraten und explizitem Value-Ziel bleibt unberührt. Es kommen weder Training noch Budget oder GPU-Positionen hinzu.

**Vorgeschlagenes Entwurfsprinzip.** Eine Architektur für latentes Schlussfolgern soll Information nach ihrer Bedeutung für spätere Rechenschritte bewahren, auch wenn sie kurzlebig oder schwer vorherzusagen ist.

Chen [39, Satz 1] konstruiert einen stationären Prozess mit 10.000 langsamen Hintergrundzuständen A und 100 schnelleren Zielklassen B. Der Vorhersageoperator gewichtet im zentrierten Code den Hintergrund U stärker als die Zielkomponente V. Mit dem Wechselwirkungsterm I gilt `T(f−E[f]) = αU + βV + αβI` bei 0 < β < α < 1. Bei beiden dort spezifizierten skalaren Zielen für JEPA und LeJEPA bewahrt jedes globale Minimum nur Hintergrundinformation. Die Trefferquote liegt bei 1 % gegenüber 99 % mit voller Beobachtung oder einem skalaren Code für B. Nahezu gleicher Loss kann sehr unterschiedliche Information bewahren. Begrenzte Präzision könnte schwache Signale verdecken. Bei reiner latenter Vorhersage könnten gelernte Zerfallsraten oder Gates den Hintergrund bevorzugen.

Eine synthetische Probe würde langsamen Hintergrund und schnell wechselnde Zielinformation auf reellen, komplexen und quaternionischen Zuständen vergleichen.

| Variante | Lernziel |
|---|---|
| SIR-0 | Nur latente Vorhersage |
| SIR-1 | Latente Vorhersage mit Varianzregularisierung |
| SIR-2 | Vorhersage eines festen aufgabenrelevanten Ziels |
| SIR-3 | Query-abhängige Vorhersage |
| SIR-4 | Vorhersage mit expliziter Abrufaufgabe |

Messgrößen wären Vorhersageverlust, erhaltene Information je Spektralmode, Abrufgenauigkeit, Robustheit gegen Rauschen und Quantisierung sowie Erhalt seltener oder kurzlebiger Information. Vor einer Freigabe wären ein festes Maß je Mode (etwa lineare Probes mit vorab festgelegter Ridge-Regularisierung), der Nachweis, dass SIR-2 als Positivkontrolle B bewahrt, eine präregistrierte Marge gegenüber SIR-2 sowie eigene Daten, Manifeste und ein separates Budget erforderlich.

### G4 – Latente Iterationen

Gewichtsteilenden Kern K=1/2/4/8 gegen gleiche Parameter- und Compute-Baselines sowie explizites CoT vergleichen. State-/KV-Commit pro Block/Position genau definieren. Für reine eingefrorene Reads Snapshot des Gedächtnisses nutzen; keine implizite Commit-Wiederholung beim K-Wechsel. Erst feste Iterationstiefen, dann auf Validation kalibriertes adaptives Halting. Nutzen als korrekte Antworten pro Zeit/Compute, nicht Tokens/s, nachweisen. Bezug: Huginn, COCONUT [10, 13].

### G5 – ATG-inspirierter Informationsfluss

Latenten Raum in Gruppen mit expliziten Übergabeadaptern teilen. Abstrakte Kommunikationskosten nicht mit physischen GPU-Bytes gleichsetzen. Bei festem Top-k und konstanter Payload sind übertragene Bytes konstant, daher kann eine Strafe allein auf die Byteanzahl kein kostengünstigeres Routing lernen. Tatsächlich variabler Aufwand (z. B. adaptive Zahl aktiver Routen oder unterschiedliche Payload-Breiten) oder unterschiedliche, begründete Route-Kosten sind erforderlich. Reale Sparse-/Block-Kernel müssen Operationen einsparen, bevor ein Hardwaregewinn gemessen werden kann.

Primzahlbasierte Modusfrequenzen sind nicht Teil dieser Roadmap ohne gesonderten neuen Forschungsantrag. Ein arithmetischer Feature-Kanal könnte später isoliert geprüft werden, falls die allgemeinere Gedächtnisarchitektur überzeugend funktioniert.

---

## 10. Konkreter nächster Coding-Auftrag

Auf dieser Basis darf ein Coding-Agent **nur den Toy-Pilot** beginnen.

- [ ] Repository und Config-Schema anlegen; G0-Environment-Report und Preflight-Vorbereitung.
- [ ] A-K- und A-T-Generator nach 4.1/4.2b mit unabhängigen Values, ohne Antwort-Input, Lag-/Kapazitäts-Bins (1, 2, 4, 8, 16, 32, 64, 128), zwei Oracles und getrennten Testmanifesten A1/A2, AT1/AT2-seen und -holdout sowie separaten A3/A4 implementieren.
- [ ] T0/T1 mit gemeinsamen Embeddings, Query-Klassifikationskopf, Loss-Masken, zwei Blöcken und W=32 implementieren.
- [ ] Leckage-/Causality-/Nah-Fern-/Reset-Tests schreiben und ausführen.
- [ ] Gemeinsame Feature-Schnittstelle implementieren: in A direkte getrennte Key-/Value-/Query-Embeddings für **alle** Memory-Modelle; in B ausschließlich post-lokaler Kontext u.
- [ ] A0 (separabler additiver Write) und D0/D1 (expliziter multiplikativer bounded Write) exakt nach Abschnitt 2.4 implementieren. Kein frei wählbarer Write-Gate. Gleiche Faktoren, Normgrenzen, FP32-State/Decay, Phasenpermutation und ein zeitlicher Commit pro Position.
- [ ] Matched Read für A0/D0/D1 nach 2.4: tied U_k, elementweises Unbinding über alle 256 Koordinaten **vor** Gate und Projektion; Einzelwrite-Fixtures und Query-Abhängigkeit prüfen. Separate A-T-Offsetfeatures für alle Modelle, Phasenkorrektur nur mit öffentlichem Δ, kein Lag-Oracle in A-K.
- [ ] D0-L und D1-L im A-T-Pflichtscreening mit exakt demselben complex128-Ridge-Lag-Read und FP32-State implementieren (θ=0-Parität; keine doppelte Rotation; Multiplikation vor Unbinding). P1/P2 als kanonische Arrays, beide D1-L-Konfigurationen trainieren. Unit-Tests, vollständige vorregistrierte Filterantworten inkl. Plain-Phase-Baseline, numerische Kondition, Zielgain und Noise-/Crosstalk-Diagnostik; Held-out-Query-Offsets aus Training/Validation ausschließen.
- [ ] L16-L (Ordnung-16 Legendre/LMU, orthogonal skaliertes LDN, ZOH; 16 Payload-Kanäle, 1024 B/Block) nach 2.4b implementieren, gleiche Ridge-Regel, State-/Impuls-/Unit-Tests und eigene Preflight-FLOPs/Rate; als zehnte A-T-Konfiguration verpflichtend trainieren. Cross-Candidate- und Gain-Tabellen sowie Offline-Zerlegung echter Forward-Beiträge für alle Zeitdecoder protokollieren.
- [ ] Spacing-Referenz (2.4c) vollständig vor Training archivieren; Testmanifest AT-Spacing für 8/16/32, exakte Integer-Query-Lags 177±s und 177 von Training/Validation/Haupt-Held-out trennen; Feature-Nähe explizit mit d_train, 8/16-minus-32-Kontrasten je Modell (auch Anker-Zielgruppe) auswerten, kein Interpolationsclaim. AT-RandomNear-Counts, Abstand/Seite, z_R/z*, Accuracy und gepaarte D1-L−L16-L-Kontraste pro N/Split/Seed/Modell; keine Änderung von H2, keine neuen Trainingskonfigurationen.
- [ ] M0 und M0-d mit 16×16 FP32-Outer-Product-State, identischen Projektionen und Query-Readout implementieren; M0 kein Zerfall, M0-d exakt der Zerfall von D0/D1 pro Matrixzeile. Matrix-State-Budget (1024 B/Block), Orthogonal-Key-Sanity und Zufalls-Key-Crosstalk testen.
- [ ] Sequentiellen Referenz-Scan, Unit-Tests, Write-Formel-/Feature-Parität und Prefill/Decode-Parität erstellen. Datengenerator und Haupttests müssen bei 512er Länge liegen; A-T-holdout-Offsets liegen bewusst zwischen trainierten Distanzen. G1 dokumentieren.
- [ ] Exklusives GB10-Zeitfenster für den kurzen Preflight und Seed-11-Screening abwarten. Zeitbudget von 4M Positionen je Variante und Aufgabenarm, sieben A-K- und zehn A-T-Trainingskonfigurationen (neun Familien, P1/P2 für D1-L und L16-L; 68M insgesamt), plus Reserve einplanen; 1M ist Zwischen-Checkpoint, gemeinsame Eskalation bis 10M. Keine konkurrierenden GPU-Jobs anstoßen.
- [ ] A-K sieben Varianten, A-T zehn Konfigurationen nach 3.1 mit gemeinsamen Budgets pro Arm laufen lassen; Kapazitätskurven, K90/K50, Retrieval bei Kontext 512, Lag 128–255 (H1 bei 16, H2-K bei 4/16 Paaren; H2-T primär D1-L−D0-L bei 2/4 Writes, beide Permutationen gleich gewichtet; separate Seen-/Held-out-Offsets; 16 Writes Stress; L16-L als starke Zeitkontrolle, T0 mit Offset als praktische Referenz), Write-/State-Norm, Matrix-Crosstalk und Decay-/Binding-Kontrollvergleiche auswerten. G2a je Arm dokumentieren.
- [ ] Bei positivem/unklarem Signal: weitere Seeds, zweite A-K-Permutation (A-T bereits beide Pflichtfaktoren), D1-U/D0-I/LRU-Kontrollen, bei Zeit-Signal D1-T-phase und D1-T-noalign, sowie getrennte gepaarte Primärtest-Auswertung G2b. Keine Neuheits-/Phasenbehauptung aus einem Bodeneffekt. Wenn M0-d vs. D0/D1 abweicht, Readout/State-Struktur diagnostizieren; falls M0 vs. M0-d abweicht, Decay-Effekt getrennt ausweisen.
- [ ] Eingefrorene Checkpoints auf getrennten A3-L/A3-D und bei Budget A4-L/A4-D testen; E1-Report ohne rückwirkende Änderung von H1/H2. Kein 2048er-Training (A5) ohne neuen Entscheid.
- [ ] Danach B (erlerntes Binding), unabhängige Overwrite-Probe und G2c-Bericht vorlegen.

**Erstes Zwischenprodukt:** Lauffähiger, reproduzierbarer Toy-Test mit sieben Kontroll-/Testmodellen T0, T1, A0, D0, D1, M0 und M0-d in A-K beziehungsweise zehn A-T-Konfigurationen inklusive beider D1-L-Permutationen, D0-L und L16-L, funktionalen Tests, Leckage- und Featureparitätskontrolle, Write-/Matched-Read-Formeltest, Lag-Alignment-Fixtures, getrennte Kapazitätskurven für A-K/A-T (Seen/Held-out), T0-Vergleich und Crosstalk-Diagnostik bei Kontext 512. Separater Extrapolationsreport folgt erst danach. Keine Arbeit an Sprachdatentraining, latentem Reasoning, Routing, Matrix-Phasendynamik M1 oder Primzahlfrequenzen ohne neuen Entscheid.

## 11. Referenzen

1. OpenAI, *Arithmetic tensor geometry*, Ausgabe 11.12.2026 (ATG-Preprint, Kommunikationskosten): <https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026>.
2. Pengbin Feng, *Arithmetic Tensor Geometry and the Cost of Sharing Information* (2026): <https://arxiv.org/abs/2612.21913>.
3. Gu et al., *On the Parameterization and Initialization of Diagonal State Space Models* (S4D, 2022): <https://arxiv.org/abs/2206.11893>.
4. Orvieto et al., *Resurrecting Recurrent Neural Networks for Long Sequences* (LRU, 2023): <https://arxiv.org/abs/2303.06349>.
5. De et al., *Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models* (2024): <https://arxiv.org/abs/2402.19427>.
6. Lahoti et al., *Mamba-3: Improved Sequence Modeling using State Space Principles* (2026): <https://arxiv.org/abs/2603.15569>.
7. Dao und Gu, *Transformers are SSMs* (Mamba-2, 2024): <https://arxiv.org/abs/2405.21060>.
8. Yang et al., *Gated Delta Networks: Improving Mamba2 with Delta Rule* (2024): <https://arxiv.org/abs/2412.06464>. Hatamizadeh et al., *Gated DeltaNet-2* (2026): <https://arxiv.org/abs/2605.22791>.
9. Sun et al., *Retentive Network: A Successor to Transformer for Large Language Models* (2023): <https://arxiv.org/abs/2307.08621>.
10. Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* (Huginn, 2025): <https://arxiv.org/abs/2502.05171>.
11. Arora et al., *Zoology: Measuring and Improving Recall in Efficient Language Models* (2023): <https://arxiv.org/abs/2312.04927>.
12. llm.mojo, veröffentlichter GB10-Benchmark (anderes Modell, nur Referenz für Preflight-Budget): <https://forum.modular.com/t/llm-gpt-2-training-in-pure-mojo-with-hand-written-cuda-and-metal-gpu-kernels/3304>.
13. Hao et al., *Training Large Language Models to Reason in a Continuous Latent Space* (COCONUT, 2024/2025): <https://arxiv.org/abs/2412.06769>.
14. Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention* (ICML 2020). Rekurrenter assoziativer Matrix-State: <https://arxiv.org/abs/2006.16236>.

15. Voelker, Kajić und Eliasmith, *Legendre Memory Units: Continuous-Time Representation in Recurrent Neural Networks* (NeurIPS 2019): <https://proceedings.neurips.cc/paper/2019/hash/952285b9b7e7a1be5aa7849f32ffff05-Abstract.html>. Originalpaper, Gl. 1–4 (LDN und Diskretisierung): <https://www.compneuro.uwaterloo.ca/files/publications/voelker.2019.lmu.pdf>.
16. Gu, Dao, Ermon, Rudra und Ré, *HiPPO: Recurrent Memory with Optimal Polynomial Projections* (NeurIPS 2020; LegT/LegS und LMU-Zusammenhang): <https://arxiv.org/abs/2008.07669>.
17. Gu, Goel und Ré, *Efficiently Modeling Long Sequences with Structured State Spaces* (ICLR 2022, S4): <https://arxiv.org/abs/2111.00396>.
18. Gu, Johnson, Timalsina, Rudra und Ré, *How to Train Your HiPPO: State Space Models with Generalized Orthogonal Basis Projections* (ICLR 2023, insbesondere Fourier/FouT): <https://arxiv.org/abs/2206.12037>.

19. Tony A. Plate, *Holographic Reduced Representations*, IEEE Transactions on Neural Networks 6(3), 623–641 (1995): <https://doi.org/10.1109/72.377968>.
20. Danihelka, Wayne, Uria, Kalchbrenner und Graves, *Associative Long Short-Term Memory* (ICML 2016): <https://proceedings.mlr.press/v48/danihelka16.html>.
21. Frady, Kleyko und Sommer, *A Theory of Sequence Indexing and Working Memory in Recurrent Neural Networks* (2018): <https://arxiv.org/abs/1803.00412>; Wiener/MMSE-Read und Vergessen.
22. Fu, Dao, Saab, Thomas, Rudra und Ré, *Hungry Hungry Hippos: Towards Language Modeling with State Space Models* (ICLR 2023): <https://arxiv.org/abs/2212.14052>.
23. Alam, Raff, Biderman, Oates und Holt, *Recasting Self-Attention with Holographic Reduced Representations* (ICML 2023): <https://proceedings.mlr.press/v202/alam23a.html>.
24. Vishwakarma und Agostino, *Phase-Associative Memory: Sequence Modeling in Complex Hilbert Space*, v1 (06.04.2026): <https://arxiv.org/abs/2604.05030v1>; ausführlicher früher Architektur-/Negativbefund zum Vektor-State: <https://arxiv.org/html/2604.05030v1>.
25. Dieselben, PAM v3 (07.12.2026): <https://arxiv.org/html/2604.05030v3>, insbesondere II-E und III-A/C (PAM vs. SAM); Code <https://github.com/gowrav-vishwakarma/qllm2>. Andere Versuchskonfiguration als v1, keine gemessene Überlegenheit bei 4,5B.
26. Sridhar und Johansen, *Echo: KV-Cache-Free Associative Recall with Spectral Koopman Operators* (07.05.2026): <https://arxiv.org/abs/2605.06997v1>.
27. Luo, Ullah, Gagné, Li und Morrissey, *MIRA: Mitigating Pole Geometry Bias in Recurrent Language Models* (06.11.2026): <https://arxiv.org/abs/2611.09412> (Abstract recherchiert; keine unabhängige Reproduktion).

**Quellen 28–38 zum Entwurf G2-Clifford – möglicher Zusatz, nicht freigegeben, neuer Entscheid nach G2.**

28. Aerts, Czachor und De Moor, *Geometric analogue of holographic reduced representation*, Journal of Mathematical Psychology (2009): <https://doi.org/10.1016/j.jmp.2009.02.005>; Preprint <https://arxiv.org/abs/0710.2611>.
29. Parcollet et al., *Quaternion Recurrent Neural Networks* (2018): <https://arxiv.org/abs/1806.04418>.
30. Tay et al., *Lightweight and Efficient Neural Natural Language Processing with Quaternion Networks* (ACL 2019): <https://aclanthology.org/P19-1145/>.
31. Brandstetter, van den Berg, Welling und Gupta, *Clifford Neural Layers for PDE Modeling* (ICLR 2023): <https://arxiv.org/abs/2209.04934>; Code <https://microsoft.github.io/cliffordlayers/>.
32. Ruhe, Gupta, De Keninck, Welling und Brandstetter, *Geometric Clifford Algebra Networks* (ICML 2023): <https://proceedings.mlr.press/v202/ruhe23a.html>.
33. Brehmer, de Haan, Behrends und Cohen, *Geometric Algebra Transformer* (NeurIPS 2023): <https://arxiv.org/abs/2305.18415>; de Haan, Cohen und Brehmer, *Euclidean, Projective, Conformal: Choosing a Geometric Algebra for Equivariant Transformers* (2024): <https://arxiv.org/abs/2311.04744>.
34. Truong Minh Huy und Edward Hirst, *Versor: A Geometric Sequence Architecture* (2026, Preprint): <https://arxiv.org/abs/2602.10195>; <https://arxiv.org/html/2602.10195v1>; Code <https://github.com/VersorAI/Versor>.
35. Ignacio María Ozcáriz Arraiza, *Geometric Versor Memory and Geometric Attention: A Clifford-Algebra Substrate for One-Shot Binding, Editing, and Order Encoding* (2026, nicht als peer-reviewed verifiziert): <https://www.researchgate.net/publication/405454000_Geometric_Versor_Memory_and_Geometric_Attention_A_Clifford-Algebra_Substrate_for_One-Shot_Binding_Editing_and_Order_Encoding>.
36. Zeyu Jia, *Beyond Diagonal State Space Models: Exact Non-Abelian Group Tracking, Solvability Barriers, and Geometric Physical Manifolds* (2026, Preprint, Abstract recherchiert): <https://arxiv.org/abs/2610.00329v1>.
37. Anif N. Shikder, Ramit Dey, Jan Minac und Lyle E. Muller, *Symmetry in Time: A Representation Theory of Linear Recurrent Memory* (2026, HyperSSM, Preprint, Abstract recherchiert): <https://arxiv.org/abs/2611.17162>.
38. state-spaces/mamba, *[Mamba-3] Quaternion States*, Issue `#959` (2026, Community-Diskussion, keine begutachtete Publikation): <https://github.com/state-spaces/mamba/issues/959>.

**Quelle zu SIR bei G3 – möglicher Zusatz, nicht freigegeben, neuer Entscheid nach G2.**

39. Tianhao Chen, [*Why JEPA and LeJEPA Can Fail at Every Global Optimum*](https://github.com/jsmy-CTH/why-jepa-can-fail/blob/main/paper/WhyJEPA.pdf). Die [Lean-Beweise im Repository](https://github.com/jsmy-CTH/why-jepa-can-fail) wurden hier nicht verifiziert.

Weitere Grundlagen (aus v0.1): RoPE <https://arxiv.org/abs/2104.09864>; Transformer gauge symmetries <https://proceedings.mlr.press/v282/wang26a.html>; Superposition <https://www.anthropic.com/research/toy-models-of-superposition>; Platonic Representation Hypothesis <https://arxiv.org/abs/2405.07987>.

---

**Versionsnotiz v0.4:** Write-Operatoren vor dem Training exakt fixiert: A0 separabel additiv, D0/D1 explizit multiplikativ als Hadamard-Produkt niedrig-rangiger tanh-Faktoren, jeweils Write-Norm ≤1. Einheitlicher direkter Key-/Value-/Query-Feature-Zugang in A, einheitlich post-lokaler Zugang in B. M0-d mit exakt gematchtem Zeilenzerfall als siebte verpflichtende Screeningvariante; Readout im Toy einheitlich auf Query-Positionen maskiert; Crosstalk-Analyse statt Interpretation von M0 als perfektem Binding-Ceiling. 1M nur Zwischenprüfung, Screening von Anfang an 4M je Variante, gemeinsames Step-up bis 10M. Kapazitätskurve 1–128 Paare, Haupttests H1/H2 bei 512 und separate Extrapolation aus v0.3 unverändert beibehalten. v0.1 bis v0.5 bleiben im Versionsverlauf verfügbar.


**Versionsnotiz v0.5 (16.12.2026):** Der v0.4-Write erhält ein passendes Query-Unbinding über dieselbe Key-Projektion vor der Rang-32-Reduktion. A0 behält exakt denselben Read, D1-U ändert lediglich das Gate. Reine Key- und explizite Zeitadressierung werden getrennt trainiert und ausgewertet: H2-K erwartet null/negativ, H2-T positiv bei analytisch ausgerichteter Phase. Kein Lag-Oracle bei Key-Abfragen; bei Zeitabfragen gleicher öffentlicher Offset für alle Modelle. Sieben Pflichtvarianten je Arm, separate Manifeste, 56M–140M Positionen im Ein-Seed-Screening; 1024 Byte State je Block unverändert. Keine Implementierung oder Messung erfolgt.


**Versionsnotiz v0.6:** D0-L ist in A-T verpflichtend (regulär invertierter analytischer reeller Lag-Read aus den bekannten Decays, gleiche 1024 B/Block State). Hauptvergleich D1−D0-L statt D1−D0. T0+Offset wird als praktische Referenz ausgewiesen. Seen und strikt in Training/Validation ungesehene Offsets werden mit eingefrorenen Checkpoints separat bei 512 ausgewertet; die zeitadressierte Interpolation ist nicht Längenextrapolation. H2-K bleibt unverändert, drei H2-Effekte simultan abgesichert. HiPPO-LegT/FouT, LMU, S4 und die notwendige Abgrenzung bekannter Theorie ergänzt. 60M–150M Positionen Screening, ein Seed; ausschließlich numerischer Basischeck, kein Modelltraining oder Retrieval-Benchmark erfolgt.


**Versionsnotiz v0.7:** A-K bleibt unverändert implementierbar. In A-T identischer komplex formulierter Ridge-Lag-Decoder (D0-L θ=0 als Spezialfall; D1-L komplex), keine doppelte Phasenkorrektur. P1/P2 als feste, explizite Faktorstufen mit kanonischen Arrays, gleich gewichteter Zeitkontrast und separate Effektberichte. Primär N=2/4, N=16 und übrige Kapazitätspunkte sekundär; Seen/Held-out unverändert. Präregistrierte Filterdiagnostik für beide Basen inkl. Plain-Phase sowie komplexe Betrags- und Realteil-Nebenkeulen, vorab algebraisch berechnet. 64–160M Positionen Screening (sieben A-K und neun A-T-Konfigurationen); Bonferroni-Familie für drei Haupt-H2-Effekte beibehalten. Zeitgenerator verlangt mehrere gleichberechtigte zulässige Kandidatenwrites, damit die niedrigere Last keinen trivialen Offset-Shortcut erzeugt. Keine SLRN-Implementierung, kein Modelltraining, keine Accuracy-/GPU-Messung, ausschließlich NumPy-Basischeck.


**Versionsnotiz v0.8 (17.12.2026):** Cross-Candidate-Filterantworten als primäre algebraische Vorhersage für N2/4, reproduzierbar berechnet. H2-T ausdrücklich rotierende vs. nichtrotierende diagonale Exponentialbasis; erwartete D0-L-Nähe zur Kandidatenheuristik ist keine Obergrenze. L16-L (Ordnung16, LMU/Legendre, ZOH, 16 Payload-Kanäle, 1024 dynamische B/Block, gleiche Ridge-Regel auf tatsächlicher Impulsbasis) ist jetzt die zehnte A-T-Trainingskonfiguration, verpflichtender sekundärer starker Vergleich; zeigt algebraisch niedrigere Cross-Candidate-Interferenz als D1-L. Gain, Write-/State-/Read-/Residual-Normen, tatsächliche Ziel-/Kandidaten-/Rest-Beiträge getrennt loggen. A-K, P1/P2, N2/4, Held-out und drei formale H2-Effekte unverändert. Screening 68–170M Positionen (7+10 Konfigurationen). Nur algebraischer FP64-Check mit NumPy/SciPy, kein Modelltraining, keine Retrieval-Accuracy oder GPU-Messung.


**Versionsnotiz v0.9 (17.12.2026):** Neuheitsabgrenzung um HRR/VSA, Associative LSTM, Frady et al./Wiener-Read, H3, Hrrformer, PAM v1/v3 (SAM), Echo und MIRA erweitert. Neue FP64-Abstandskurve reproduziert: L16-L auf 32er-Grid stärker, D1-L-P1/P2 bei 4/8/16 stärker, bei 24 nur P1; 48/64 nichtmonoton. Neuer rein evaluativer AT-Spacing-Test mit drei Abständen, untrainiertem Anker 177, symmetrischem Ziel und unabhängigen Manifesten; AT-RandomNear getrennt vom Abstand zu erzwungenen Kandidaten. Test-/Run-Report und Go/No-Go entsprechend ergänzt. Gemeinsames Key-Zeitfenster-Retrieval und state-bytematched PAM/VSA/Echo-Kontrollen als Anschlussforschung; keine Freigabe zusätzlicher Trainingsarme. 7+10 Screenings, 68–170M Positionen, 1024 B/Block, Haupt-H2-Familie und Tests in A-K/E1 unverändert. Nur algebraische Basisrechnung und Literaturarbeit, kein trainiertes SLRN, keine Retrieval-Accuracy oder GPU-Messung.


**Versionsnotiz v0.10 (17.12.2026):** AT-Spacing bleibt ein reiner sekundärer Resolutionstest; exakte Lag-Disjunktheit ist keine Trennung kontinuierlicher Offset-Features. Tabelle zum nächsten trainierten und Haupt-Held-out-Offset, modellinterne 8/16-minus-32-Kontraste mit zusätzlichem Anker-Stratum und deskriptiven Differenz-von-Differenzen ergänzt. 32 ist der kleinste trainierte Fern-Kandidatenabstand auf verschobenem Query-Gitter; die Kontraste erfassen Basisauflösung plus möglichen Shift der Kandidatenstruktur, keine vollständige kausale Trennung. Alle Offsets, Daten, Basisrechnung, Haupttests, Modelle, Trainings-/Evaluationsbudgets unverändert; kein Training oder Modellbenchmark.


**Versionsnotiz v0.11 (17.12.2026):** Fünf Korrekturen aus dem G1-Review, ohne neue Trainingskonfigurationen: (1) A-K: Last pro Query protokolliert, Primärmetriken auf Volllast-Zellen, Sequenzlast-Kurve sekundär (4.1). (2) Memory-off-Kontrolle als Replay mit von Beginn an maskierten Gedächtnis-Reads statt State-Reset vor der Query (4.3). (3) Swap-Test und strukturelle Obergrenze 50,1953125 % für M0 in A-T bei N=2, mit FP32-Fixture (2.5). (4) H-Decay-Vorzeichen einheitlich M0-d−M0. (5) Bestätigungs-CI über Seeds und das Ergebnis „Präzision nicht erreicht“ fixiert (7.1); Lernratenplan über 10M mit konstanter LR nach Warmup, 4M als Präfix (3.2, 6). Nachtrag nach Review: gemeinsames Testmanifest über Seeds mit gemeinsamem Resampling und gekennzeichneter Präzisionsabschätzung (7.1); Budgets in vollen Updates (4.001.792 / 10.002.432 Positionen), Resume-Parität und Volllast-T0-Gate (3.2, 6); Kennungen v011 und Report-Felder für Lastpolitik und Präzisionsstatus (3.2, 8).

**Versionsnotiz v0.12 (18.12.2026).** G2-Clifford – möglicher Zusatz, nicht freigegeben, neuer Entscheid nach G2. Abschnitt 1.3, Abschnitt 9 (C0–C5) und die Quellen [28–38] ergänzen v0.11. Der Entwurf trennt die Rechtsbindung mit Einheitsschlüsseln, feste Phasen und nichtkommutative Übergänge bei gleichem Zustandsbudget. Der berichtete FP64-Algebracheck betrifft nur Identitäten. SIR [39] ist ein weiterer möglicher Zusatz bei G3, nicht freigegeben, neuer Entscheid nach G2. Beide Vorschläge lassen den Piloten unverändert und fügen weder Training noch Budget hinzu.
