\# E4 Evaluation Protocol â€” Amendment v2.1



\*\*Date:\*\* 2026-12-28

\*\*Training integration SHA:\*\* `36c4a53f262dbb07cbd9cc723269399f88760a40`

\*\*Status:\*\* Prospective amendment, agreed before production training.



This amendment supplements the locked v2 experimental protocol. All provisions not explicitly amended remain unchanged.



\## 1. Production training



Retain the locked E4 training configuration, including all three seeds per arm, AMP, learning rates, objectives, training assets, batch size and epoch count.



Engineering validation, resume equivalence, optimization sanity checks and independent SHA-256 asset verification have passed.



No further pilot-based hyperparameter selection is permitted.



\## 2. Primary evaluation gates



Compare Arm B against the corresponding Arm A checkpoint for each pretraining seed.



\- Random-negative edge AUC improvement â‰¥ 0.10 and greater than twice the paired seed SD.

\- Two-hop hard-negative edge AUC improvement â‰¥ 0.08 and greater than twice the paired seed SD.

\- Morphological feature reconstruction RÂ² degradation no greater than 0.05.

\- Downstream macro F1 improvement â‰¥ 1 percentage point and greater than twice the paired seed SD on at least one predefined downstream dataset.



The primary morphology guard uses the MLP2 probe, identical evaluation folds and inner-training-only standardization, consistent with the existing evaluation methodology.



Ridge reconstruction is a separate secondary diagnostic.



\## 3. Secondary structural diagnostics



Report:



\- Degree RÂ².

\- Clustering coefficient RÂ².

\- Node mean common-neighbor RÂ².

\- Two-hop non-edge common-neighbor RÂ².



Broader topology recoverability is supported if at least two of the latter three metrics improve by â‰¥ 0.05 absolute RÂ² and exceed twice their paired seed SD.



Degree is reported as a mechanistic diagnostic but does not count toward this criterion because degree recoverability is architecturally constrained, as indicated by E3c.



The three qualifying metrics are correlated and must not be treated as independent confirmations.



These diagnostics do not modify the primary manipulation or downstream gates.



\## 4. NuCLS structural transfer



Evaluate structural recoverability on NuCLS using slide-grouped five-fold evaluation, MLP2 probes and the same structural target definitions and negative-sampling methodology.



Intersect NuCLS slide identifiers with the E4 training WSI identifiers before evaluation.



Exclude overlapping slides from the primary transfer analysis and report overlapping slides separately where feasible.



If reliable slide matching cannot be established, explicitly disclose this limitation and do not claim transfer to verified unseen slides.



Original GrapHist pretraining overlap remains a limitation even when E4-specific overlap is excluded.



\## 5. Morphology diagnostics



Report linear Ridge reconstruction RÂ² and feature-group reconstruction RÂ² for the frozen checkpoint and both experimental arms.



Define feature groups from the documented input feature specification, including intensity, morphology and texture. Explicitly record the feature-column mapping before inspecting production outcomes.



Use identical groups, folds, preprocessing and probe settings across arms.



A mean paired reduction exceeding 0.10 RÂ² in any predefined feature group is a morphology-degradation flag.



This flag is non-gating but precludes an unqualified claim that morphology was preserved.



\## 6. Representation diagnostics



Use entropy-based effective rank calculated from the singular values of centered, unstandardized PanNuke real-node embeddings.



Exclude virtual nodes.



Use the same deterministic node selection for all checkpoints and report results separately for each PanNuke fold.



Normalize singular values to a probability distribution and calculate effective rank as the exponential of its Shannon entropy.



Also report the cumulative explained variance of the first five principal components.



These metrics investigate alternative explanations involving representation dimensionality and concentration. They do not establish topology-specific causality.



\## 7. Statistical conventions



For each pretraining seed, calculate the mean paired difference between Arm B and Arm A over identical evaluation folds.



Calculate the mean and sample standard deviation of these three paired differences using ddof=1.



Use identical probe seeds across arms and folds. If multiple probe seeds are used, average them within each pretraining-seed and fold combination before calculating paired differences. Fix the number of probe seeds before production evaluation.



Report:



\- Individual per-fold results.

\- Individual paired pretraining-seed differences.

\- Mean paired difference.

\- Sample SD (ddof=1).

\- Population SD (ddof=0), for transparency.



The decision convention is ddof=1 for both primary and secondary variability checks. This is a prospective clarification and tightening of the original protocol.



The twice-SD rule is a heuristic robustness criterion, not a statistical significance test.



\## 8. Run failures and computational accounting



If a run fails, rerun the same seed once using the identical configuration.



Distinguish infrastructure failures from numerical instability.



If only two valid paired seeds remain, report the available results and classify gate conclusions as provisional.



Report attempted updates, successful optimizer updates, AMP-skipped updates, runtime and available resource measurements.



Acknowledge that Arm B uses approximately 1.5 times the training compute of Arm A based on preliminary runtime measurements. Report actual measured production runtimes.



\## 9. Additional sanity comparisons



Report Arm A versus the original frozen GrapHist checkpoint as a non-gating comparison.



Any reproduction of the original pilot is documentation-only and cannot trigger changes to the locked production experiment.



\## 10. Outcome interpretation



\### Outcome 1a: Manipulation passes, downstream passes



The structural intervention improved adjacency recoverability while satisfying the primary morphology guard and demonstrated downstream improvement under the predefined criteria.



Do not attribute the downstream improvement exclusively to topology.



\### Outcome 1b: Manipulation passes, downstream fails



The structural intervention improved adjacency recoverability while satisfying the primary morphology guard, but did not demonstrate the predefined downstream improvement.



This does not establish that topology is irrelevant.



\### Outcome 2: Manipulation fails, downstream passes



Downstream improvement was observed, but the intended structural manipulation was not established under the predefined criteria.



\### Outcome 3: Manipulation fails, downstream fails



The tested intervention did not satisfy the predefined manipulation or downstream criteria. The utility of topology remains unresolved.



For every outcome, broader topology-recoverability claims require the secondary structural criterion to pass.



Qualify morphology claims if the secondary morphology-degradation flag is triggered.



\## 11. Seed-0 engineering check



Any seed-0 fast check is engineering-only.



It may verify checkpoint loadability, finite outputs, valid tensor shapes, expected training completion and absence of numerical corruption.



Scientific metrics must not influence hyperparameters, early stopping, seed selection, reruns or abandonment of the remaining production runs.



Where feasible, suppress or withhold scientific metric output until all six runs are complete.



\## 12. Evaluation code provenance



Record the training integration SHA and current evaluator and probe-script hashes before production launch.



Freeze additional evaluation implementations before inspecting production scientific outcomes.



Document all subsequent evaluation-code changes and their reasons.



No outcome-dependent changes to the evaluation criteria are permitted.
