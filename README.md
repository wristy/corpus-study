# Reflections of Human Mathematical Cognition in NLP Corpora and Large Language Models

Code and data for the paper

> Ke Wei Zhang, Varshini Chinta, Sashank Varma.
> **Reflections of Human Mathematical Cognition in NLP Corpora and Large Language Models.**
> NeurIPS 2026 Workshop: Developmental Perspectives on AI.

The paper is in [`paper/`](paper/Reflections_of_Human_Mathematical_Cognition_NeurIPS2026_DevAI.pdf).

We measure the statistical structure of numbers and arithmetic problems in the Pile and ask
whether Pythia-12B-deduped, which was trained on it, reflects that structure in its behavior
(number production, the problem size effect) and in its latent representations (a compressed
number line, a memory fact network).

This repository contains only the code, data and outputs behind the figures and tables in the
paper.

---

## Layout

```
corpus-study/
├── paper/                      the paper (PDF)
├── environment.json            software versions, model settings, hardware (Table 1)
├── data/
│   ├── pile_number_distribution.json                 4.78B integers from the Pile, aggregated
│   ├── pile_arith_matches_full_fresh_deduped.jsonl   204,073 verified "a op b = c" expressions
│   ├── generations_multi.csv                         Pythia-12B number production, 1,000 runs
│   └── representation/                               token audits for the hidden-state extraction
├── scripts/
│   ├── scan_numbers.py, scan_numbers.sbatch          extract integers from the Pile
│   ├── scan_pile_local.py, scan_pile_local.sbatch    extract and verify arithmetic expressions
│   ├── extract_number_reps.py                        per-layer hidden states for 1–100
│   ├── extract_number_extras.py                      extra number read-outs used by the arithmetic analysis
│   └── extract_arith_reps.py                         per-layer hidden states for "a op b ="
├── notebooks/
│   ├── 00_setup.ipynb
│   ├── 01_corpus_scan.ipynb
│   ├── 02_number_distribution.ipynb
│   ├── 03_metrics_powerlaw.ipynb
│   ├── 04_arithmetic_main.ipynb
│   ├── 04c_sec_twodigit_model_sweep.ipynb
│   ├── 05_number_representation.ipynb
│   ├── 05b_number_line_mds_v2.ipynb                  corrected classical-MDS number line (Fig 5)
│   └── 99_archive/
│       ├── metrics.ipynb                             draws Fig 1 and Fig 8
│       └── number.ipynb                              draws Fig 3
└── results/
    ├── figures/
    │   └── v2/                                       outputs from 05b_number_line_mds_v2
    └── tables/
```

---

## Paper → code and outputs

| Paper | Notebook | Output in `results/` |
|---|---|---|
| Table 1 (environment) | — | `environment.json` |
| Fig 1 — numbers 1–100 in the Pile (Sec 3.1) | `01_corpus_scan`, `99_archive/metrics` | `figures/numbers_1_100_combined.png` |
| Fig 2 — arithmetic problems by result *c* (Sec 3.2) | `03_metrics_powerlaw` | `figures/fig2_arith_freq_pooled.png` |
| Fig 3 — number production task (Sec 3.3) | `02_number_distribution` (generation), `99_archive/number` (figure) | `figures/number_multi_combined.png`; fit without 1 and 100: `figures/number_multi_combined_excl_1_100.png` |
| Fig 4 — 4-shot surprisal, operands 1–100 (Sec 3.4) | `04c_sec_twodigit_model_sweep` | `figures/figD_pythia12b.png`; accuracies and correlations: `tables/part7_stats_table.docx` (from Part 7 of `04_arithmetic_main`) |
| Fig 5a — power-function fit of the MDS number line by layer (Sec 3.5) | `05b_number_line_mds_v2` (paper text); `05_number_representation` (older checked-in plot) | `figures/v2/r2_power_by_layer.png`, `tables/number_mds_layer_stats_pythia-12b-deduped_corrected_v2.csv`; older: `figures/part5nb_number_mds_layer_profile.png` |
| Fig 5b — layer-pooled number line (Sec 3.5) | `05b_number_line_mds_v2` (paper text); `05_number_representation` (Part 8, older) | `figures/v2/number_line.png`, `figures/v2/power_fit.png` (pooled R² = 0.892); older: `figures/part5nb_number_line_pooled_figure5.png` |
| Fig 6 — cosine similarity vs. problem size, layer 3 (Sec 3.6) | `05_number_representation` (Part 9) | `figures/part5nb_arith_problem_size_scatter.png` |
| Fig 7 — arithmetic problems by operation (App. B) | `03_metrics_powerlaw` | `figures/fig3_arith_freq_by_op.png` |
| Fig 8 — frequency by digit count (App. C) | `99_archive/metrics` | `figures/1a_freq_vs_digits_ab.png`, `figures/fit_1a_digits(a)+digits(b).png`, `figures/1b_freq_vs_digits_c.png`, `figures/fit_1b_digits(c).png` |
| Fig 9 — zero-shot accuracy and surprisal, single-digit addition (App. D) | `04_arithmetic_main` ("Heatmaps: Accuracy and Surprisal", run with `K_SHOT = 0`) | not checked in |
| Table 9, Fig 17 — single-digit arithmetic, 4-shot (App. E, G) | `04_arithmetic_main` (Part 5) | `tables/part5_stats_table.docx`, `figures/part5_1digit_direct_surprisal_heatmaps.png` |
| Tables 2–8, Figs 10–16 — smaller Pythia models (App. F) | `04c_sec_twodigit_model_sweep` | `tables/part9b_inv_appendix.tex`, `tables/part9b_inv_stats_all_models.csv` / `.docx`, `figures/figD_pythia{70m,160m,410m,1b,1_4b,2_8b,6_9b}.png`, raw per-cell results in `tables/part7_sweep_raw/` |
| Fig 18 — layer-wise problem size effect (App. H) | `05_number_representation` (Part 9) | `figures/part5nb_arith_problem_size_layer_profile.png`, `tables/arith_problem_size_layer_stats_pythia-12b-deduped.csv` |

Some notebooks also contain exploratory analyses that are not reported in the paper. Re-running
them will write additional files to `results/`.

---

## Running

Run the notebooks in numeric order from the `notebooks/` folder.

1. `00_setup` — installs the Python packages and points the Hugging Face caches at `hf/`.
2. `01_corpus_scan` — scans `EleutherAI/the_pile_deduplicated` with the scripts in `scripts/`
   (SLURM job files included) and writes the two Pile files in `data/`. The cached outputs are
   checked in, so this step can be skipped.
3. `02`–`05` — analyses and figures. `04`, `04c` and `05` need a GPU for Pythia inference;
   `04c` caches every (model, operation) result in `results/tables/part7_sweep_raw/` and skips
   it on re-run.

Hidden-state caches (`data/representation/*.npz`) are not checked in; `05` regenerates them with
the `extract_*` scripts. The corrected number-line notebook `05b_number_line_mds_v2` ships with a
cached `data/representation/number_hidden_states_1_100_pythia-12b-deduped.npz` so Fig 5 can be
reproduced without a GPU.

---

## Environment

| | |
|---|---|
| python | 3.9.12 |
| torch | 2.7.0+cu126 |
| transformers | 4.52.4 |
| accelerate | 1.10.1 |
| model | EleutherAI/pythia-12b-deduped (revision step143000) |
| dtype | torch.float16 |
| GPU | NVIDIA H200 (150 GB) |

Pile (deduplicated): `EleutherAI/the_pile_deduplicated`.
