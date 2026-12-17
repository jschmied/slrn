## 9. Later experiments from v0.1 (not approved)

The following roadmap preserves the further architecture ideas, but it is **not a current coding or training assignment**. Approval only after G2 has been passed or clearly evaluated, and after a new budget decision.

### G2-Joint – Joint content and time addressing (after G2, new experiment decision)

A-K and A-T answer different questions on separate checkpoints and do not prove a joint flexible memory. In a later stage, the same state should store several values per key over time and retrieve the right values via the key *and* the time context. An exact global lag query already identifies the value when there is at most one write per position; an additional key field would then be redundant. Hence a genuinely two-dimensional task: two or more keys are written, with independently drawn values, in each of two or more publicly defined time windows. Exactly one write per (key, time window); order/position within the window is randomized. The query contains the key and the time window (public lag interval boundaries), not the exact write position. Several candidates share the key or the window; neither the key alone nor the time alone is sufficient.

Possible analytical starting point: ridge read for a target range D from the same basis with b_D=sum_{d∈D}b(d) (or a mean fixed in advance; afterwards the same RMS normalization), then, as before, tied-key Unbinding before the rank-32 read. Compare against key-only / time-only, query interventions with the same history for both fields, T0 with identical public features, and state-byte-matched VSA, matrix/PAM/SAM, Legendre and suitable Echo/SSM controls. All dynamic bytes count (including additional time- or key-dependent states); fix new target ranges/spacing and independent cases in advance. H-Joint must first be preregistered and budgeted; it is not an approved coding/training assignment. Only with genuinely joint selection does a multi-hop / latent-iteration test (G4) follow. This combination remains a research question and is not claimed as new: temporally structured bindings have also been studied in VSA/HDC.

### G3 – Small language model pilot

Compare T0, the best hybrid, D0/M0/M0-d, and a close established recurrent baseline. Conceivable start: d_model=768, 16 blocks, GQA 12/4, SwiGLU 2048, vocabulary 16384, about 113M transformer parameters, rank 128, M64/C16, W512. With 16 blocks, read/write projections and the gate can add parameters in the range of many millions; count the actual active parameters, and adjust the FFN for controlled parameter matching.

Shared tokenizer, documented data revision, separate document splits, and equal optimization/data search budgets. 10M/100M tokens at 16384 tokens per batch correspond to roughly 610/6104 updates; this is screening, not proof of mature LLM scaling. A loss tolerance of +0.10 nats/token from v0.1 means about 10.5 % higher perplexity and is to be treated as a possibly clear quality loss. Compare learning curves fairly by tokens, FLOPs and measured training time; exact recall and long contexts separately.

### G4 – Latent iterations

Compare a weight-sharing core K=1/2/4/8 against baselines with equal parameters and compute, and against explicit CoT. Define the state/KV commit per block/position exactly. For pure frozen reads, use a snapshot of the memory; no implicit repeated commit when K changes. First fixed iteration depths, then adaptive halting calibrated on validation. Demonstrate the benefit as correct answers per time/compute, not tokens/s. Reference: Huginn, COCONUT [10, 13].

### G5 – ATG-inspired information flow

Split the latent space into groups with explicit hand-over adapters. Do not equate abstract communication costs with physical GPU bytes. With a fixed top-k and a constant payload, the transferred bytes are constant, so a penalty on the byte count alone cannot learn cheaper routing. Actually variable effort (e.g. an adaptive number of active routes or different payload widths) or different, justified route costs are required. Real sparse/block kernels must save operations before a hardware gain can be measured.

Prime-number-based mode frequencies are not part of this roadmap without a separate new research proposal. An arithmetic feature channel could later be tested in isolation, if the more general memory architecture works convincingly.

---
