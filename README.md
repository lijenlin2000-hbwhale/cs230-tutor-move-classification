# When Does Pedagogical Intent Require Context?
## Deep Learning for Tutor-Move Classification in Math Tutoring Dialogue

Given one labeled MathDial tutor turn, predict the teacher-selected move: **Focus**, **Probing**, **Telling** or **Generic**. Does the preceding learner turn help compared with the tutor text alone or an unrelated learner turn? Does a two-turn history help? Given identical retained turns, does a hierarchical encoder improve on flat RoBERTa?

## Quickstart

Open a WSL2 or Linux x86-64 terminal in the extracted directory containing this README. Use CPython 3.13 with pip and venv, GNU Make and GNU coreutils. Allow about 3 GB of disk and 1 GB of available RAM. A CPU is sufficient.

```bash
make help
make setup
make quickstart
make reproduce
```

To stop at the first failed command, paste this single line:

```bash
make help && make setup && make quickstart && make reproduce
```

Setup creates `build/venv/` and installs wheels from the PyTorch CPU index and PyPI. If CPython 3.13 is named `python3`, use `make setup PYTHON=python3`. For a complete local wheelhouse, set `PIP_NO_INDEX=1` and `PIP_FIND_LINKS=/path/to/wheelhouse` for setup. Subsequent commands run offline. Allow roughly a minute for setup, 10–20 seconds for quickstart and a few seconds for reproduction on a comparable WSL2 CPU. Download speed affects setup.

Quickstart checks package integrity, runs **nine tests**, then exercises four-class classification on **eight invented dialogues** using a local tokenizer and randomly initialized models. Look for `Ran 9 tests`, `OK` and `Overall result: PASS`. Reproduction verifies 36 development and 23 held-out aggregate cells, writes eight files to `build/results/` and checks their hashes. Every output should end in `OK` in the checksum listing.

## Where to look

```text
Makefile, requirements-*.txt     Reviewer commands and CPU dependency pins
science/snapshots/6af83ec/src/tutoring_context/   Parsing, grouping, preprocessing, evaluation
science/training/                Historical model and training components
science/heldout/                 Input, batching, scoring and verification kernels
science/protocol-extract.md      Frozen input and evaluation rules
configs/                         Frozen configurations and projected settings
evidence/                        Fit identities, aggregate scores, confusion counts and contrasts
scripts/                         CPU demo, synthetic fixtures, checked probe and freeze definitions
tests/test_submission.py         Aggregate and plotting regression tests
verify.py, render.py             Verify evidence and regenerate result assets
figures/                         Four SVG previews, architecture.py and B3.sha256
PROVENANCE.json, PACKAGE.sha256  Scientific source identities and package integrity
build/results/                   Regenerated outputs (created by make reproduce)
```

## Experiments and implementation

Names below resolve under `science/training/`. The demonstration uses `science/heldout/g11_inputs.py` and `g11_predict.py` for encoding and batching. It uses one small flat classifier for five input policies.

| Experiment | Historical code | What the CPU example exercises |
|---|---|---|
| E0a / E0b | `e0a.py`, `e0b.py` | Train-only majority and unigram TF-IDF/logistic baselines |
| E1 | `e1.py` | Tutor-only encoding and four-logit forward |
| E2 / E2R-LM v2.1 | `e2_data.py`, `e2r_training_data.py` | Real or length-matched unrelated learner context, missing history and target retention |
| E3-k2 / E3-k4 | `e3_k2_encoding.py`, `e3_k4.py` | Chronological two-turn history and exploratory four-turn backfill |
| E4 | `e4_model.py` | Matched k2 content, shared turn encoder, packed GRU, backward pass and one AdamW step |
| E1-L / E1-P | `e1_l_probe.py`, `e1_p.py` | All 13 first-token probe levels and the partial-tuning parameter groups |

The demo checks verbatim copies of the probe and freezing functions against their originals. The private EA1 human review of selected development errors is described in the separate course report.

## Results

E2 minus E2R-LM v2.1 averaged **+0.008042** macro-F1 on development and **−0.003595** on held-out data. Each held-out seed interval included zero. These metrics measure prediction of annotations. Learning outcomes and preservation of learner cognitive work require separate evidence.

Open the SVGs in `figures/` for immediate viewing. After `make reproduce`, the four B.3 PDFs are in `build/results/`:

- `architecture.pdf` shows the flat and hierarchical pathways.
- `paired-forest.pdf` shows fitted-pair differences and conditional intervals.
- `focus-probing.pdf` shows directional confusion rates.
- `e1-l-depth.pdf` shows development probe performance by representation level.

The same directory contains `main-models.tex`, `class-f1.tex`, `paired-seeds.tex` and `macros.tex`. These are generated numerical outputs. Run `sha256sum -c figures/B3.sha256` from the package root to recheck all eight. The final report uses revised layouts and additional figures. `make clean` removes the generated assets and plot cache and retains the venv and previews.

## Historical execution and attribution

Full historical runs require the revision-specific research checkout, frozen split assignments, certified input projections, donor maps, pretrained snapshot, selected checkpoints for replay, and the original software and GPU environment. The historical E1 command form was `python -m tutoring_context.e1 --config configs/e1.json` in that checkout. The reviewer commands above use only bundled synthetic or aggregate inputs. Neural classifier comparisons used seeds 42/43/44. The intervals condition on fitted models and the frozen donor map. Historical development and held-out neural scoring used different precision policies.

MathDial (Macina et al., 2023) was pinned at `b06c020a0a1f57a87577fec33e657b63e7eb476e`. Its source notice specifies CC BY-SA 4.0 and the archived dataset card specifies CC BY 4.0. The course report follows the pinned source notice for excerpts. The historical encoder was RoBERTa-base (Liu et al., 2019), revision `e2da8e2f811d1448a5b465c236feacd80ffbac7b`, with MIT listed on the model card. [MathDial source](https://github.com/eth-nlped/mathdial/tree/b06c020a0a1f57a87577fec33e657b63e7eb476e) · [Dataset card](https://huggingface.co/datasets/eth-nlped/mathdial) · [Model card](https://huggingface.co/FacebookAI/roberta-base)

Lijen Lin completed the Stanford CS230 project with assistance from ChatGPT and Codex and takes responsibility for the submission. The final report gives the full contributions, disclosure and acknowledgments.
