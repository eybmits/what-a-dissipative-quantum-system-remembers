# The Form of Dissipation Shapes What a Quantum Reservoir Remembers

[Paper](paper/dissipation_qrc_pra.pdf) · [arXiv:2608.14181](https://arxiv.org/abs/2608.14181) · [Try it](#try-it-in-ten-seconds) · [Reproduce the figures](#reproduce-the-paper) · [Cite](#cite)

![Left: memories stored in five spins with independent decay in red and with collective decay in blue. Right: two waves that cancel.](assets/cover.jpg)

*Left: memories stored in five spins, with independent decay (red) and collective decay (blue). At the rim a memory lasts, at the
center it is lost. Right: two waves that cancel, as emissions do in a dark state.*

**Loss usually erases a memory. It can also protect one.** A quantum reservoir computer keeps a memory of its past inputs, and
dissipation sets how long this memory lasts. This repository contains the paper, the code and the data that show that the *form* of the
dissipation, and not only its rate, decides what survives strong loss.

## The idea

![Fig. 1 of the paper: inputs are written into interacting spins, stored and read. With independent decay the memory leaks out, with collective decay the emissions cancel.](assets/idea.png)

- **Storing.** When spins decay independently, strong loss erases the memory. When they decay collectively, their emissions can
  cancel, and strong loss holds the memory in such dark states through the quantum Zeno effect.
- **Writing.** Every new input mixes with the inputs already stored. Theorem 1 says how many inputs a long memory combines on average: the
  memory lifetime times the fraction of the signal that one input mixes. Theorem 2 says how to limit this: if the input amplitude
  falls as the inverse square root of the lifetime, the number stays finite.
- **Reading.** A memory is only useful if a finite number of measurements can recover it. The form of the dissipation, the input
  amplitude and the number of measurements therefore have to be chosen together.

![Fig. 3 of the paper: capacity over the loss rate, test of Theorem 1, capacity over the memory lifetime, and capacity over the number of shots.](assets/results.png)

*Fig. 3 of the paper. (a) At strong loss the collective channels keep their memory, while independent decay loses it. (b) For long memories, the
number of combined inputs approaches that of Theorem 1. (c) A very long memory recalls many past inputs only if the input is
weak. (d) How much of the memory a finite number of shots recovers.*

## Try it in ten seconds

```bash
git clone https://github.com/eybmits/what-a-dissipative-quantum-system-remembers.git
cd what-a-dissipative-quantum-system-remembers
python -m pip install -r requirements.txt
python examples/quickstart.py
```

The example simulates four spins and counts how many past inputs a linear readout recalls:

```text
loss rate   independent decay   collective decay
     0.25                11.5               13.5
        1                 8.2               11.1
        4                 5.5               13.8
       16                 4.0               15.9
       64                 1.1               16.5
```

Independent decay loses the memory as the loss grows. Collective decay keeps it.

## Use it for your own work

**Try your own dissipation.** A reservoir takes any list of jump operators and rates. This compares opposite phases with
dephasing, from the folder `examples/`:

```python
from quickstart import SPINS, capacity, collective
from qrc import dissipators

opposite = collective(16.0, phases=(1, 1, -1, -1))
dephasing = dissipators.dephasing(SPINS, 1.0)
print(f"{capacity(opposite):.1f} {capacity(dephasing):.1f}")     # 9.7 0.0
```

**Choose the input amplitude.** With independent decay and opposite phases, the best amplitude falls as the inverse square root of the memory
lifetime. If the lifetime grows by a factor of four, halve the amplitude. With few measurements, start from a stronger input.

**Test the theorems on another reservoir.** They hold, under the conditions stated in the paper, for classical and quantum reservoirs whose
state evolves linearly at each input. [`run_lifetime.py`](experiments/run_lifetime.py) computes the memory lifetime, the mixing
fraction and the mean number of combined inputs. [`check_input_rotations.py`](experiments/check_input_rotations.py) and
[`check_leak.py`](experiments/check_leak.py) check the conditions of Theorem 1.

**Open questions.** Which form of dissipation gives the longest memory that can still be read? How should an input be shaped to reach
the dark states? Does the advantage of collective decay grow with the number of spins?

## What is in here

| Folder | Content |
|---|---|
| [`paper/`](paper) | the paper, its LaTeX source and the figure script |
| [`examples/`](examples) | the short example above |
| [`src/qrc/`](src/qrc) | library for small open quantum systems as reservoirs, with tests in [`tests/`](tests) |
| [`experiments/`](experiments) | the simulations of the paper |
| [`data/`](data) | all records, with a [guide to their fields](data/README.md) |
| [`proofs/`](proofs) | the [three-spin proof](proofs/three_spin_proof.pdf) of Appendix C 2 and the [programs](proofs/programs) that check it |

## Reproduce the paper

You need Python 3.10 or newer. The figures and the paper also need LaTeX.

```bash
tar -xzf data/results.tar.gz                 # the records, into results/
python paper/figures/make_figures.py         # Figs. 2 to 4
cd paper/figures && pdflatex fig1_concept.tex && cd ../..
cd paper && latexmk -pdf dissipation_qrc_pra.tex && cd ..
python -m pytest                             # tests of the library
```

The checks of the three-spin proof have their own [instructions](proofs/programs/README.txt).

## Code

Every script describes its stages at the top. Full runs take minutes to hours. Some scripts continue an interrupted run, others start
their record file anew, so keep a copy of `results/` before you rerun a stage.

| Script | Content | Place in the paper |
|---|---|---|
| **Storing** | | |
| `run_dark_projection.py` | recall, eigenvalues and decay rates over the loss rate, and tests that the memory sits in the dark states | Figs. 2, 3(a), App. D 1 |
| `run_jump_families.py` | the same recall for hopping, dephasing, and gain and loss | Fig. 3(a) |
| `run_strong_loss.py` | larger loss rates and the scaled input amplitude | Fig. 3(a), App. D 2 |
| `run_equal_phase_exact.py` | exact capacity of equal phases up to strong loss | App. D 1 |
| `run_sizes.py` | three, four and six spins | App. D 1 |
| `run_leak_size.py`, `run_residual_decay.py` | decay rate of the dark modes, and independent decay that remains | App. D 1 |
| **Writing** | | |
| `run_lifetime.py` | memory lifetime, mixing fraction, mean number of combined inputs and capacity | Fig. 3(b), (c), App. D 2 |
| `check_input_rotations.py`, `check_leak.py` | conditions of Theorem 1 for the five spins | App. B 2 |
| `run_scaling_limit.py` | the limit of Theorem 2 against the full master equation | App. D 2 |
| `run_field_control.py` | constant part and input part of the field reversed separately | App. D 2 |
| `run_spin_orders.py` | three spins at strong loss | App. C 2 |
| **Reading** | | |
| `run_clock.py` | capacity with a finite number of shots, and the linear response | Fig. 3(d), App. D 3 |
| `run_amplitude_map.py` | capacity over loss rate and input amplitude | Fig. 4, App. D 3 |
| `run_shot_noise.py`, `run_equal_phase_input.py`, `run_weak_loss.py` | best amplitude at long lifetimes, stronger inputs, weak loss | App. D 3 |
| **Shared by the scripts** | | |
| `psim.py`, `pscore.py`, `exact_capacity.py`, `run_five_spin_orders.py`, `common.py` | five-spin simulator, sampling and readout, exact covariances, order recursion, seeds | App. A, B 1 |

## Cite

```bibtex
@misc{Baumann2026,
  title         = {The Form of Dissipation Shapes What a Quantum Reservoir Remembers},
  author        = {Baumann, Markus and Fink, Itamar and Wittmann, Johannes and Linnhoff-Popien, Claudia and Stein, Jonas},
  year          = {2026},
  eprint        = {2608.14181},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2608.14181}
}
```

The files of arXiv version 2 are in the release
[v2.0](https://github.com/eybmits/what-a-dissipative-quantum-system-remembers/releases/tag/v2.0).

Questions and ideas are welcome as [issues](https://github.com/eybmits/what-a-dissipative-quantum-system-remembers/issues). Code and data are
under the [MIT license](LICENSE).
