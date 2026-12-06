# Pre-Specified Intervention Protocol — Option 2 (Diagnostic + Objective Intervention)

## 1. Scope & Framing
- Objective intervention: We modify the pre-training objective starting from the full 11M-graph `graphist.pt` checkpoint (continued pre-training on a fixed TCGA subset, 3 random seeds) and measure effects on (a) leak-free structural probes, (b) homophily-split ACM alpha channels, and (c) downstream Macro F1 (PanNuke 40x, NuCLS slide-grouped CV, BRACS WSI-grouped CV).
- Known limitation (explicit): Continued pre-training initialized from a GraphMAE optimum is biased toward the SCE-only control due to optimization/representation inertia.
- Benchmark parity notes:
  - PanNuke 40x: Exact reproduction of `main_cell.py` (5-class Macro F1; Breast Dead-class support = 13 cells total across 3 folds, reported alongside 4-class non-Dead note).
  - NuCLS: Evaluated via 5-fold slide-grouped CV (`StratifiedGroupKFold`) because official `splits/fold_*.csv` files are absent from the Hugging Face snapshot; NOT a direct reproduction of the paper's `26.57%` figure.
  - BRACS: WSI-grouped 5-fold CV is primary unless `metadata.csv` confirms zero WSI overlap between official train and test splits.

## 2. Arms (3 Seeds Each, Matched Steps / LR / TCGA Subset)
- **Arm A (Control):** Continued pre-training with GraphMAE SCE loss only.
- **Arm B (Intervention):** Continued pre-training with SCE + bidirectional edge masking (BCE) + degree regression (MSE), virtual-node edges strictly excluded.
- **Arm C (Conditional — Architectural Confound Check):** Triggered if the 100-graph overfit sanity check shows Edge BCE drops cleanly while Degree MSE stalls (indicating `acm_gin`'s incident-weight normalization conflicts with degree counting). Runs SCE + bidirectional edge masking only.

## 3. Pre-Specified Manipulation Check (Required Before Interpreting Downstream F1)
Evaluated on PanNuke 40x under the frozen, leak-free val-selected 3-fold probe protocol (3-seed mean ± std, Arm B vs. Arm A):
- **Primary Manipulation Check (Arm B vs. Arm A):**
  - Random-negative Edge ROC-AUC gain >= +0.10 AND > 2x seed std, AND
  - Degree Recon R² gain >= +0.15 AND > 2x seed std.
- **Conditional Manipulation Check (Arm C vs. Arm A, if triggered):**
  - Random-negative Edge ROC-AUC gain >= +0.10 AND > 2x seed std.

## 4. Pre-Specified Downstream Gate (PanNuke 40x / NuCLS / BRACS WSI-CV)
- **Meaningful downstream lift:** Paired Macro F1 gain >= +1.00 pt AND > 2x seed std on at least one benchmark.

## 5. Outcome Interpretation Matrix (No Post-Hoc Moving Goalposts)
1. **Manipulation Check PASS + Downstream F1 FLAT:** Clean confirmation of the diagnostic finding—combinatorial topology is restored in the representations without lifting downstream cell/ROI typing beyond the linear lower bound.
2. **Manipulation Check PASS + Downstream F1 LIFT:** Learned non-linear structural interactions outperform the hand-crafted linear lower bound.
3. **Manipulation Check FAIL:** Report strictly as an intervention failure; diagnose architectural (`acm_gin` normalization) vs. initialization (GraphMAE optimum inertia) causes via Arm C; make NO claim about whether topology helps downstream F1.
