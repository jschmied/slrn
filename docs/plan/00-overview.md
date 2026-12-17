# Spectral Latent Reasoning Network (SLRN)

**Research and experiment plan | Version 0.11 | 2026-12-17**

**Target platform:** NVIDIA DGX Spark (GB10, 128 GB unified memory)  
**Status:** Architecture proposal and test protocol. No SLRN model implemented, no SLRN run measured.  
**Current scope:** toy pilot for memory and spectral recurrence only.  
**Previous version:** v0.10; v0.11 adopts five corrections from the G1 review: load per query in A-K with full-load primary cells, a clean memory-off control, a swap test and structural ceiling for M0 in A-T, a unified H-Decay sign, a fixed confirmation CI across seeds and a fixed learning-rate schedule. No new training configurations; main tests H1/H2, budgets and state budget (1024 B/block) unchanged.

---
