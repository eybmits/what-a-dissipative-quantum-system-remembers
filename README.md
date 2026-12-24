# The form of dissipation shapes what a quantum reservoir remembers

Manuscript source, code and data for the paper by Markus Baumann, Itamar Fink, Johannes Wittmann,
Claudia Linnhoff-Popien and Jonas Stein, [arXiv:2608.14181](https://arxiv.org/abs/2608.14181) (version 2).

The rate of dissipation is the usual control of a quantum reservoir computer. The paper shows that the form of the
dissipation decides whether a memory survives strong loss, and how it is stored, written and read:

- **Storing.** With collective decay, the quantum Zeno effect holds the memory in dark states, and it lasts longer
  the stronger the loss.
- **Writing.** Two theorems. The first gives the mean number of inputs that a stored signal combines, and the second
  shows that a weaker input, scaled to the lifetime, keeps this number finite however long the memory lasts.
- **Reading.** The stationary state decides how much of a memory a finite number of measurements recovers.

- Revised version: [paper](paper_pra/dissipation_qrc_pra.pdf), LaTeX source and figure script in `paper_pra/`
- arXiv version 2: [paper](paper_v2/dissipation_qrc.pdf), LaTeX source in `paper_v2/`
- Data behind every figure: `paper_v2/data/snapshot.json`; raw records: `paper_v2/data/raw_results.tar.gz`
- Three-spin limits (Appendix C 2 of the revised version, Appendix D of arXiv version 2): proof in
  [`proofs/three_spin_proof.pdf`](proofs/three_spin_proof.pdf), interval certificates in `paper_v2/certificates/spin_certificates.zip`.
  Its `README.txt` explains how to run them. `paper_v2/certificates/three_spin_limits.pdf` is the earlier note for arXiv version 2

Sections 3.1 and 3.2 of the paper use exact expectation values; Sec. 3.3 counts measurements with the
rewinding protocol, which restarts the reservoir and repeats the inputs that the memory holds. Five-spin runs use eight fixed seeds unless the paper states
fewer.

## Reproduce

```bash
python -m pip install -r requirements.txt     # numpy, scipy, matplotlib, pytest; figures also need LaTeX
python paper_v2/figures/make_figures.py       # Figs. 2-7 from paper_v2/data/snapshot.json; prints the rank correlations of Appendix E.5
cd paper_v2/figures && pdflatex fig1_concept.tex && cd ../..   # Fig. 1 (TikZ)
cd paper_v2 && latexmk -pdf dissipation_qrc.tex && cd ..       # the paper
```

To rebuild the snapshot from the raw records, unpack them at the repository root and export; this reproduces
`snapshot.json` byte for byte:

```bash
tar -xzf paper_v2/data/raw_results.tar.gz     # creates results/
python paper_v2/figures/export_snapshot.py
```

The revised version uses the same raw records and eight more, in `paper_pra/data/new_results.tar.gz`. Unpack both at the repository
root, then run `python paper_pra/figures/make_figures.py` for Figs. 2 to 4 and `latexmk -pdf dissipation_qrc_pra.tex` in `paper_pra/`.

## Code

The raw records come from these scripts; each one documents its stages, and they run for minutes to hours.

| Script | Content |
|---|---|
| `experiments/run_dark_projection.py` | five-spin memory, spectra, decay rates and every decay rate of Fig. 2d, dark-state model, erasure, change per input for mode-matched and other input patterns, added independent decay |
| `experiments/run_jump_families.py` | exchange, gain/loss and dephasing; kernel of the dissipator |
| `experiments/run_review_runs.py` | scaled amplitude, slow modes up to large loss, local dephasing, signal size |
| `experiments/run_clock.py` | recall time at four input amplitudes, finite sampling, budgets and crossings with the rewinding protocol, linear response of the stationary state, input on one spin |
| `experiments/run_five_spin_orders.py` | exact order distribution of the five-spin capacity against the mixing law |
| `experiments/run_scaling_limit.py` | the scaling limit for independent decay and the opposite-phase channel, and the order recursion at fixed squared amplitude per leak (Fig. 4d, Appendices B.4 and E.3); `--analyse` prints the numbers |
| `experiments/run_sizes.py` | memory against the loss rate at three, four and six spins (Fig. 6) |
| `experiments/run_amplitude_map.py` | capacity over loss rate and input amplitude, exact and sampled; `--analyse` prints the numbers of Appendix E.4 |
| `experiments/run_leak_size.py` | leak coefficient of the equal-phase channel at three to six spins |
| `experiments/run_spin_orders.py` | three-spin order shares at a fixed and at a scaled amplitude; prefactor scan |
| `experiments/theory/order_law/reconstruct.py` | exact check of the mixing law for reset reservoirs (Appendix B.3) |
| `experiments/run_equal_phase_exact.py` | revised version: exact capacity of the equal-phase channel up to large loss |
| `experiments/run_lifetime.py` | revised version: memory lifetime, fraction of the signal that each input mixes with, mean order and capacity (Figs. 3b and 3c) |
| `experiments/run_field_control.py` | revised version: constant and input part of the field reversed separately |
| `experiments/run_residual_decay.py` | revised version: added independent decay with equal and opposite phases, and independent decay alone at the same rates |
| `experiments/run_equal_phase_input.py` | revised version: stronger inputs at strong loss for equal phases, opposite phases and independent decay |
| `experiments/run_weak_loss.py` | revised version: three channels at equally weak loss and a fixed budget |
| `experiments/run_shot_noise.py` | revised version: best input amplitude at a finite number of shots and long lifetimes |
| `experiments/check_input_rotations.py` | revised version: conditions (1) and (2) of Theorem 1 for the five spins |
| `experiments/check_leak.py` | revised version: condition (3) of Theorem 1 for the five spins |
| `experiments/referee_checks/` | training-set, prefactor and principal-direction checks |

The scripts share an independent Pauli-basis simulator and shot sampler
(`experiments/theory/finite_shots_vs_gamma/psim.py` and `pscore.py`), seeds and jump operators from
`experiments/run_final_scaling.py`, capacities from `experiments/run_ipc_wide.py`, and the reservoir library in
`src/qrc/`; `python -m pytest` runs the tests of that library.

## Cite

```bibtex
@misc{Baumann2026,
  title         = {The form of dissipation shapes what a quantum reservoir remembers},
  author        = {Baumann, Markus and Fink, Itamar and Wittmann, Johannes and Linnhoff-Popien, Claudia and Stein, Jonas},
  year          = {2026},
  eprint        = {2608.14181},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2608.14181}
}
```

## License

MIT; see [LICENSE](LICENSE).
