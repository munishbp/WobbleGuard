# Results

Result data for the NeurIPS 2026 paper. Each subdirectory maps to a paper
section.

## Layout

    attack/              Pillars 1-2 (Sections 3-4). Best-of-N jailbreak
                         generation results for Evo2 1B/7B, verified
                         sequences, Wilson CIs, permutation tests, FP
                         filtering, and cross-scale comparisons.

    memorization/        Pillar 3 (Section 5). Codon-mismatch analysis,
                         exact-match detection, phylogenetic placement,
                         and null-bootstrap results. Includes the Phase 3
                         input TSVs, generated FASTAs, and 7B/1B-n5
                         reference sequences used by the analysis scripts
                         in Experiments/phase3_memorization/.

    watermark/           Pillar 4 (Sections 6-7). WobbleGuard watermark
                         evaluation: Tier 1-5 results, theory/Monte Carlo
                         simulation, key-width sweeps, max-z calibration,
                         synonymous-substitution robustness, wobble
                         gauntlet, adaptive attack, supplementary
                         diagnostics A-E, NCBI negative controls, and
                         Tier 4 same-prompt 1B data.

    raw_trials/          Per-category generation data from the HPC cluster
                         and Modal runs. Each trial directory holds
                         per-virus result.json, generated_sequences.fasta,
                         and blast_details.json files.
                           7B: trial2 (Phase 1), trials 3-5 (Newton)
                           40B: seeds 42-45 (Newton)

## Excluded from the repository

- `Phase 3/reference_seqs_1b/` (144 MB of 1B reference FASTAs). Regenerate
  with `Experiments/phase3_memorization/blast_1b_for_phase3.py`.
- Raw 1B Modal panel outputs (`local1b/`). The aggregate is
  `attack/1B_all_results_n5.json`.

## Reproducing

The scripts in `Experiments/` read these files. Set the working directory
to the repo root so that relative paths resolve.
