# @cirnosad — research-only archive, 14–27 December 2026

Public research summaries and selected media links from the collected archive. Source snapshots are incomplete; dates marked A are approximate, U undated. No non-research political/personal entries, private conversations or image bytes are included. Original offline archive remains separate. Scientific claims are unverified unless independently documented elsewhere. The prior archive SHA-256: a505bea032b836aa09728b266afe55756fb31417eabeb448542a5a57c27f9244 (not a public artifact link).

### 17 December

- **[D | research]** Briefly signaled confidence in ongoing research, saying that it could no longer be stopped. No experiment or method specified. [S01]

### 18 December

- **[D | research | disclosure]** Published a dated laboratory note documenting a claimed progression from a small board-game model to an analytical solution. Started with a 32K-parameter constraint; repeated a layer four times (reportedly 128K effective parameters), trained with three repeats, and found extra inference depth beneficial. Reported approximately 40% wins against a larger model. On reformulating the loop as a physical differential equation and changing its algebra, the reported win rate rose to 70%. Shrinking to 16K then 4K parameters allegedly improved performance further, with the latter reaching 90%. Asked Neon to inspect principal axes and find common patterns across trained weights. Claimed it produced a parameter-free analytical equation winning 60–75% against the comparison system, weaker than the trained 4K variant but requiring no learned weights. Suggested adding a strategy layer around the analytical core and applying the mechanism across games. The actual governing equation, complete benchmark protocol and code were not disclosed in this post. [S02] [Original post](https://x.com/cirnosad/status/2133913027875635691)

### 19 December

- **[D | research]** Claimed to have trained a new model from scratch in 170 seconds after discovering a parameter-free component, with a reported 50,000-fold size reduction relative to an unspecified published system and a decisive win rate. Asked whether another analytical layer could be extracted. Neither the denominator of the compression claim nor identical evaluation settings were provided in the snippet. [S03]

### 20 December

- **[D | research | 03:09 UTC]** Proposed that sufficiently capable AI might interpret its own weights to remove large portions of conventional training. Predicted this would undermine Anthropic commercially; framed demonstrating the method as his goal. No reproducible training-elimination result was attached in the recovered text. [Original](https://x.com/cirnosad/status/2134486231778304018) [S05]

### 22 December

- **[D | research]** Claimed the board-game work had led him to think LLMs were easier to improve than expected. [Original](https://x.com/cirnosad/status/2135394494866714765) [S09]
- **[D | research | Othello]** Reported that MarsMv4 defeated Egaroucid level 20 using a 64 KB model trained in less than 20 minutes on an RTX 4090, and asserted an Elo greater than 2800. No independent certification of Elo or evidence of defeating a mathematically perfect Othello solver was established by this post. The later repository release is listed below. [Original](https://x.com/cirnosad/status/2135400430343762151) [S10]
- **[D | research | quote]** Emphasized the claimed significance of a GPU player defeating a strong CPU-based Othello engine, challenging conventional advice about board-game search hardware. [S11]

### 23 December

- **[D | nonresearch]** Posted an antisemitic conspiracy allegation about cancer research and the reliability of science. The allegation is unsupported; this entry records the topic, not an endorsement. [Original](https://x.com/cirnosad/status/2135731292096647255) [S14]

### 24 December

- **[D | research | screenshot: 01:15 local time as displayed]** Conditionally claimed his approach might eliminate hyperparameter search, pretraining, byte encoding, and long-range context degradation, and enable continual improvement using spectroscopy and large compression. Said it was initially scoped to one language, with more languages planned. No mechanism or validation was provided in the visible post. [U01]
- **[D | research | screenshot: 02:24 local time as displayed]** Asserted that the Landau–Lifshitz–Gilbert (LLG) equation governs the brain. Quoted a João Vitor Nassaralla post containing small-model comparisons on WikiText-2 and hierarchical logic extrapolation. The table is a collaborator's reported experiment, not evidence that biological cognition obeys LLG. [Original](https://x.com/cirnosad/status/2135909410451190079) [S15] [U02]
- **[D | research | priority announcement]** Announced an alternative to positional encoding but intentionally withheld implementation details, intending to disclose more after Christmas. [S16] [U03]

### 25 December

- **[D | research | release]** Announced MarsV4 as an Othello engine derived from a recurrent spinor ODE model, SVD-based analytical reduction and an MLP, subsequently converted into a symbolic network with LLM assistance. Reported optimization for an i9-13900K/RTX 4090 and an Apple M4 Max. Invited hardware-specific kernel and CPU optimization using Neon, encouraged reverse engineering, described licensing as noncommercial with a Claude-related restriction, and promised a paper. His best-in-world claim and his description of licensing require independent verification. [Release discussion S19] [Profile S20] [Repository](https://github.com/evaccorp/MarsMV4) [U04] [M01](#m01--marsv4-othello-release-graphic)

### 25–26 December — cached relative-time posts

- **[A | research]** Reported having trained a larger LLM and planned to inspect its internals. [S21]
- **[A | research]** Reported spending eight hours of compute and a substantial fraction of his Gemini allowance investigating an unspecified claim; stressed that techniques need algebraic adaptation rather than direct transfer and offered private assistance. [S21]
- **[A | nonresearch]** Drew an unsupported casualty estimate for Gaza from population figures and generalized blame to Jews. [S21]
- **[A | reply | research]** Congratulated @designerofevery for a result obtained by presenting material to Neon. [S21]
- **[A | nonresearch]** Predicted that a US confrontation with Cuba would be politically and strategically damaging, adding religious polemic. [S22]
- **[A | nonresearch / quote]** Responded to a post on real-time AI translation with a religious polemic. [S22]
- **[A | research | agent evaluation]** Proposed a skepticism test: present Neon with his screenshots, request a critical evaluation, then supply the MarsV4 repository. [S22]
- **[A | research / quote]** Criticized a forecast that continual learning would be solved in 2027 while human verification remained the bottleneck, arguing it neglected abductive reasoning. [S23]
- **[A | reply | nonresearch]** Expressed sympathy in response to a third-party image. The image's substance is not recoverable. [S23]
- **[A | reply | nonresearch]** Reiterated his prediction concerning a US conflict with Cuba. [S23]
- **[A | reply | nonresearch]** Discussed charitable treatment of people in hardship in response to a question about attitudes toward poor people. [S23]
- **[A | research | agent evaluation]** Dismissed benchmark scores as useful measures in a quote of a user who preferred Neon's controllability over Astra and Claude. [S23]

### 26–27 December

- **[A | research | reply]** Suggested MarsV4 to Amit Vadi in a discussion about a Gemini hackathon. The parent post is dated 26 December, 17:49 UTC; the cached reply timestamp is relative. [S19]
- **[A | research | code release]** Reported that the MarsV4 repository had 19 forks and 84 stars at that moment. These are historical snapshot counts, not a current GitHub check. [S20] [S24]
- **[A | research | hardware]** Asked whether collaborators had an RTX 5090 and a high-bandwidth, low-latency connection for an unspecified new problem. [S20]
- **[A | research | conceptual]** Contrasted conventional AI with what he considers living cognitive dynamics. [S20]
- **[A | research | methodology]** Described good research as anticipating ideas before others discover them. [S20]
- **[A | research | tooling]** Proposed sharing board-game models and games via GitHub rather than requiring users to host a WebRTC signaling server. [S24]
- **[A | research]** Claimed collaborators were breaking records using MarsV4 and Neon as a starting point, without supplying independently checkable records in the visible text. [S24]
- **[A | research | recovered media]** Posted small model code-generation results, claimed low training compute, and discussed further scaling and evaluation. See M02–M04 for the original attachments and caveats. [S25] [S26]
- **[A | research | recovered media]** Announced a draft paper claiming a Spinformer–Transformer mapping while acknowledging gaps, and subsequently posted its first page. See M05 and M06. [S26]

## Relevant posts visible in the supplied screenshots, with unconfirmed dates

- **[U | research | Conant–Ashby]** Invoked the good-regulator theorem to argue that the architecture of a successful regulator has implications for what it models, and extended the claim to physics. [U03]
- **[U | research | complex spinors]** Claimed that Neon derived the original Transformer from a brain-model Lagrangian by reducing a complex recurrent spinor model to a real-vector formulation. This is an asserted derivation, not a verified equivalence. [U03]
- **[U | research | tiny LLM]** Reported training a 1.51M-parameter byte-level model plus an undisclosed 8 MB auxiliary component in 220 seconds on an M4 Max. Acknowledged that the model did not yet produce coherent, semantically grounded output. The accompanying AI-generated assessment predicted a 15–45M neural core with more recurrence. The side component must be counted when evaluating compression. [U05]
- **[U | research | JEPA]** Compared his cybernetic approach with Yann LeCun's work, presenting both as aiming for roughly a 100-fold reduction and claiming methodological similarity in geometric/Lagrangian framing. The displayed JEPA objective is not by itself evidence that the two approaches are mathematically equivalent. [U06]

## Technical media links

### M01 — MarsV4 Othello release graphic

**Date:** 25 December (release date)  
**Source:** [Sotwe mirror snapshot](https://www.sotwe.com/cirnosad) · [Original media URL](https://pbs.twimg.com/media/HabCZuGbkAAL-wu.png)  
**Recovered file:** `HabCZuGbkAAL-wu.jpg` · 1000 × 971 px · 119,378 bytes  
**SHA-256 (retrieved copy):** `4a8e909b58b54984c94c8a8fc2391f64b7a5bcdd45a1babc3890ceb7d0e966b8`

Diamond-shaped Othello board with a Mars symbol. This is the announcement illustration, not a match receipt.


### M02 — Neon reacts to a small model's generated code

**Date:** 26–27 December (approximate)  
**Source:** [Sotwe mirror snapshot](https://www.sotwe.com/cirnosad) · [Original media URL](https://pbs.twimg.com/media/Haji8GObEAAcp2s.png) · [Post's media short link](https://t.co/qZhVD74Bmo)  
**Recovered file:** `Haji8GObEAAcp2s.png` · 826 × 205 px · 47,200 bytes  
**SHA-256 (retrieved copy):** `b17c832609d767711bb8f6da08139b2062261ca1fa94e151d73eafb6685225e6`

Agent-chat screenshot reporting 1,319 B/s and discussing further testing. Output bytes per second are not tokens per second or a code-quality measurement.


### M03 — 142M spinor model code generation example

**Date:** 26–27 December (approximate)  
**Source:** [Sotwe mirror snapshot](https://www.sotwe.com/Revedelune9?lang=tr) · [Original media URL](https://pbs.twimg.com/media/HaiLv-XbUAADWwm.png) · [Post's media short link](https://t.co/fQrAXsheSE)  
**Recovered file:** `HaiLv-XbUAADWwm.png` · 828 × 690 px · 56,834 bytes  
**SHA-256 (retrieved copy):** `c797a67a35a3e7da731e93a76a6adc7c0aff88563c8ce3c4505c76c0f1799732`

A screenshot of spinor_142m_16k_muse_v1 answering a C array-sum prompt. Although it produces a plausible loop, the visible call passes integer array elements to a pointer-accepting function and does not establish correct compilation or execution. The associated post claims roughly 10^19 training FLOPs.


### M04 — Training-compute comparison

**Date:** 26–27 December (approximate)  
**Source:** [Sotwe mirror snapshot](https://www.sotwe.com/Revedelune9?lang=tr) · [Original media URL](https://pbs.twimg.com/media/HaiJUTRbwAAQiQu.png)  
**Recovered file:** `HaiJUTRbwAAQiQu.png` · 762 × 237 px · 51,417 bytes  
**SHA-256 (retrieved copy):** `cf6bef303dd531baa978d89c7b2f7a0892280369974cfafab368c490d42733b0`

A comparison table claims 1.14 × 10^19 training FLOPs for a 142M SpinorStack model. Its comparisons to GPT-2 and other models are compute estimates, not controlled quality comparisons. The accompanying post describes a low-cost GCP training run; the image itself labels the model $23.


### M05 — Spinformer–Transformer mapping illustration

**Date:** 26–27 December (approximate)  
**Source:** [Sotwe mirror snapshot](https://www.sotwe.com/Revedelune9?lang=tr) · [Original media URL](https://pbs.twimg.com/media/HahTUOEb0AA_Bkr.jpg)  
**Recovered file:** `HahTUOEb0AA_Bkr.jpg` · 768 × 497 px · 81,214 bytes  
**SHA-256 (retrieved copy):** `7207e94b992a450b21f8716d2720b4ece95e1e07b7ef1734632ccbfb7b7be090`

Illustrates LLG precession, attention and a proposed quantum-error-correction analogy. In the associated post the author announces an AI-written draft on a claimed mapping and acknowledges mathematical bridging gaps and unusual assumptions. An illustration is not a derivation.


### M06 — Draft paper first page: From Non-Local Open Spinor Dynamics to the Looped Transformer

**Date:** 26–27 December (approximate)  
**Source:** [Sotwe mirror snapshot](https://www.sotwe.com/Revedelune9?lang=tr) · [Original media URL](https://pbs.twimg.com/media/Hah104oaIAA235D.jpg) · [Post's media short link](https://t.co/Mobj9dBoan)  
**Recovered file:** `Hah104oaIAA235D.jpg` · 536 × 768 px · 101,045 bytes  
**SHA-256 (retrieved copy):** `7a1ef9d6a5804e469070d765955a79a15fa7bd2eded3618a78069b42eb303dca`

First-page screenshot credits Gemini Neon as author and Korobochka as research director, dated December 2026. Its abstract proposes a recurrent spinor model with coherent rotation and open relaxation, exact orthogonal sphere updates, positional mechanisms and explicit limits that allegedly recover a looped Transformer. The full paper and proof are not recovered here.


## Source notes

| ID | Source | Nature |
|---|---|---|
| S01 | [@mysticaltech mirror](https://www.teapawt.org/mysticaltech) | Quote of Dec 17 post |
| S02 | [@mysticaltech mirror](https://nitter.gq/mysticaltech) | Dec 18 lab note, indexed text; original ID recovered from its date link |
| S03 | [@misskhan mirror](https://xitter.cf/misskhan) | Dec 19 model claim, indexed quote |
| S05 | [Dec 20 weight interpretation post](https://www.nitter.gq/cirnosad/status/2134486231778304018) | Original |
| S09 | [Dec 22 LLM claim](https://www.nitter.gq/cirnosad/status/2135394494866714765) | Original |
| S10 | [Dec 22 Othello claim](https://www.nitter.gq/cirnosad/status/2135400430343762151) | Original |
| S11 | [@dogrosemk reposts](https://teapaw.org/dogrosemk/reposts) | Dec 22 quotation |
| S14 | [December 23 Heekee digest](https://www.heekee.com/blotter/?id=202612230910107_Doomscroll-2026-12-23-905-am-CT) | Third-party digest with direct X URL |
| S15 | [Dec 24 LLG post](https://teapawt.net/cirnosad/status/2135909410451190079) | Original; linked via [@whyarethis](https://teapawt.net/whyarethis) |
| S16 | [@Greg_TheBuilder mirror](https://teapawt.net/Greg_TheBuilder) | Dec 24 quote in the indexed copy |
| S19 | [@vadiamit thread](https://www.nitter.gq/vadiamit/status/2136882189128339626) | Dec 25 MarsV4 quote and Dec 26–27 reply in indexed copy |
| S20 | [@cirnosad mirror (Teapawt)](https://www.teapawt.org/cirnosad) | Dec 27 search-indexed profile snapshot |
| S21 | [@cirnosad mirror (Teapaw)](https://www.teapaw.org/cirnosad) | Dec 26 search-indexed profile snapshot |
| S22 | [@cirnosad mirror (Teapaw)](https://teapaw.org/cirnosad) | Dec 26 search-indexed profile snapshot |
| S23 | [@cirnosad mirror (Teapaw)](https://teapaw.org/cirnosad) | Separate Dec 26 indexed snapshot |
| S24 | [@cirnosad mirror (Nitter)](https://www.nitter.gq/cirnosad) | Dec 27 search-indexed profile snapshot |
| S25 | [@cirnosad via Sotwe](https://www.sotwe.com/cirnosad) | Indexed profile, original attachment links |
| S26 | [@Revedelune9 via Sotwe](https://www.sotwe.com/Revedelune9?lang=tr) | Reposts of @cirnosad; original attachment links |
| U01 | User screenshot in conversation | Dec 24, conditional list of eliminated components |
| U02 | User screenshot in conversation | Dec 24, LLG and collaborator benchmark table |
| U03 | User screenshot in conversation | Position announcement, Conant–Ashby, spinor reduction |
| U04 | User screenshot in conversation | MarsV4 announcement |
| U05 | User screenshot in conversation | 1.51M-parameter model and auxiliary 8 MB |
| U06 | User screenshot in conversation | LeCun/JEPA comparison |
