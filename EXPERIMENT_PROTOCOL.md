# Pre-Specified Intervention Protocol (v2 — Post-Gate #1 Lock)

## 0. Gate #1 Amendment (Documented Before TCGA Pre-Training or Downstream Evaluation)
- Commit `5b23d22` originally specified Arm B as SCE + bidirectional edge masking (30%) + degree regression, with conditional Arm C (no degree head) if Degree MSE stalled.
- Local Gate #1 diagnostics on 2,000 PanNuke graphs (unseen fold_2 probes; zero downstream cell-typing F1 evaluated) established:
  1. **Degree head rejected (Arm C triggered):** Pure degree-only training stalled at unseen Deg R² = 0.150 (trDeg = 0.774), and adding the degree head to edge reconstruction dropped unseen Rand Edge AUC by -0.121 (0.761 -> 0.640) and Feat R² by -0.113.
  2. **30% edge masking rejected on coordinate-free planar graphs:** Simultaneous 50% node + 30% edge masking collapsed unseen Edge AUC to 0.558; even decoupled 30% edge masking reached only +0.037 over Arm A while hurting Feat R² (-0.149).
  3. **Locked intervention:** Decoupled Two-View GraphMAE + GAE (View 1: original GraphMAE SCE with 50% node masking; View 2: clean unmasked features + observed-adjacency centered-cosine BCE, virtual-node edges excluded). On the 2k dry run, this achieved +0.162 Rand Edge AUC, +0.131 2-hop Hard-Neg Edge AUC, and +0.036 Mean-Dist R² over Arm A while keeping Feat R² within -0.036.

## 1. Scope & Framing
- Objective intervention (not called GrASP): Continued pre-training from the full 11M-graph `graphist.pt` checkpoint on a fixed, WSI-diverse TCGA-BRCA subset (3 random seeds, matched steps and LR schedule).
- Explicit limitation: Initialization from a converged GraphMAE optimum favors the SCE-only control due to optimization/representation inertia.
- Benchmark parity notes:
  - PanNuke 40x: Exact `main_cell.py` reproduction (5-class Macro F1; Breast Dead-class support = 13 cells across 3 folds, reported alongside 4-class note).
  - NuCLS: 5-fold slide-grouped CV (`StratifiedGroupKFold`; NOT a direct reproduction of the paper's 26.57% due to missing official split CSVs).
  - BRACS: WSI-grouped 5-fold CV is primary (official 899-ROI test split has 98.4% WSI overlap with train: 885/899 test ROIs from 257 shared WSIs).

## 2. Arms (3 Seeds Each, Matched Compute & TCGA Subset)
- **Arm A (Control):** Continued pre-training with GraphMAE SCE loss only.
- **Arm B (Primary Intervention — Two-View SCE + GAE):** View 1 = GraphMAE SCE (`mask_rate=0.5`); View 2 = centered-cosine observed-adjacency BCE (`em=0.0`, virtual-node edges excluded, strictly within-graph negatives).
- **Arm B2 (Optional Secondary — only if Kaggle T4 timing budget permits 9 runs):** View 2 with light bidirectional edge masking (`em=0.10`), testing masked vs. observed adjacency reconstruction.

## 3. Pre-Specified Manipulation Check (PanNuke 40x Val-Selected 3-Fold Probe, 3-Seed Mean ± Std)
Required before interpreting downstream F1 (Arm B vs. Arm A):
1. **Random-negative Edge ROC-AUC:** gain >= +0.10 AND > 2x seed std.
2. **2-hop Hard-negative Edge ROC-AUC:** gain >= +0.08 AND > 2x seed std (rules out coarse oversmoothing).
3. **Morphology preservation guard:** Feature Recon R² drop <= 0.05 relative to Arm A (rules out catastrophic feature collapse).
- Degree Recon R² and Node Mean-Dist R² are logged as secondary diagnostics.

## 4. Pre-Specified Downstream Gate (PanNuke 40x / NuCLS Slide-CV / BRACS WSI-CV)
- **Meaningful downstream lift:** Paired Macro F1 gain >= +1.00 pt AND > 2x seed std on at least one benchmark.

## 5. Outcome Interpretation Matrix
1. **Manipulation Check PASS + Downstream F1 FLAT:** Confirmed diagnostic null—adjacency structure is restored in `H` (including 2-hop separation) without lifting downstream cell/ROI typing beyond the linear lower bound.
2. **Manipulation Check PASS + Downstream F1 LIFT:** End-to-end adjacency-preserving pre-training captures interactions beyond hand-crafted linear features.
3. **Manipulation Check FAIL (including Feat R² collapse > 0.05):** Report strictly as an intervention failure; make no claim about whether topology helps downstream F1.
