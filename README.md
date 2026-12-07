# Written, Not Trained

**An LLM repairs a deployed fault detector from a single error, and the repair carries over to new machines.**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24713965.svg)](https://doi.org/10.5281/zenodo.24713965)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)

**English** · [Español](README.es.md) · Paper: [PDF (EN)](paper/t2w_en.pdf) · [PDF (ES)](paper/t2w_es.pdf)

---

When a deployed model first misses a new kind of fault, there is usually **one** example of it, not a dataset. Retraining from one example does little, and fine-tuning tends to wear down what the model already knew. This repository tests a different repair: a large language model reads the network's code and the single error, **reasons about the physics, and writes the fix directly into the weights**. No gradients, no optimiser, no automated search over accuracy.

## The result in one paragraph

On a vibration-based bearing-fault detector with one fault class deleted, given **one window of the missed fault and five healthy windows**, the LLM restores inner- and outer-race detection by **+77 to +86 points** without breaking the other classes. It does so with **three LLMs from two vendors** (Claude Opus 5.5, Claude Sonnet 5.5 and the open-weights Qwen3.8-27B on a single GPU), and beats every rival given the same information (an anchored gradient, even with its configuration picked by looking at the test; a textbook kurtosis rule; a one-shot prototype patch; a CNN) on a clean CWRU test **and on average across five machines from other laboratories, four of them published after the LLM's training cutoff**, with 95 % confidence intervals above zero. Ball faults, which lack a clean spectral signature, are the hard case.

![Main result](docs/img/resultado_principal.png)

| Missed fault | Network | CWRU, clean test | Mean of 5 new machines |
|---|---|---|---|
| Inner race | Deployed network (detector deleted) | 46.7 | 45.6 |
| | Claude Opus 5.5 · Sonnet 5.5 · **Qwen3.8-27B** | 65.9 · 66.0 · **66.1** | 66.8 · 65.5 · **66.2** |
| | Best rival | 57.2 (prototype) | 48.9 (gradient, tuned on test) |
| Outer race | Deployed network (detector deleted) | 38.1 | 42.9 |
| | Claude Opus 5.5 · Sonnet 5.5 · **Qwen3.8-27B** | 59.5 · 59.5 · **57.9** | 59.3 · 59.6 · **59.1** |
| | Best rival | 55.3 (gradient, tuned on test) | 43.0 (prototype) |

*Balanced accuracy (%), mean of 5 draws of the single error. New machines: HAUST-LDV, HS Aalen 6314, WUST, SUT-STEL and MCC5-THU, with an alarm threshold calibrated on each machine's healthy recording. Sources: [exp. 11](experiments/11_generality/RESULTADOS.md), [exp. 12](experiments/12_other_vendor/RESULTADOS.md).*

## Everything we tested

Fifteen experiments, in the order they were run. Each one has a protocol committed **before** its evaluation.

| # | Question | Answer | Status |
|---|---|---|---|
| [01](experiments/01_cwru_zero_data) | Can an LLM write a bearing-fault network from physics, with no data at all? | Yes: 58.5 % on 4 classes (chance: 25 %). As a starting point it is worth 1–3 labelled examples per class. | Done |
| [02](experiments/02_task_battery) | Does that work beyond bearings? | Digits 60 %, human activity 60.5 %, speech 47 %: 2.3–6× chance. | Done |
| [03](experiments/03_llm_size_sweep) | Can small open LLMs do it? | No: Qwen2.5 0.5B–14B, 0 working networks out of 15. | Done |
| [04](experiments/04_online_weight_learning) | Can the LLM install a missing class from 20 cases? | Ball detection 0 → 79–83 %, overall 85.5 % on a clean test, tied with gradient fine-tuning. | Done |
| [05](experiments/05_cross_machine) | Does the edited network transfer to a machine published after the cutoff? | HAUST-LDV: 91.3–93.9 % for the LLM's networks vs 23.6–78.9 % for gradient methods. | Done |
| [06](experiments/06_automated_loop) | Does it hold with an automated loop, 5 draws, 4 machines? | Partly: gradient wins on the same machine (83.1 vs 74.1 %); LLM wins clearly on 1 of 3 new machines. | Done |
| [07](experiments/07_sensitivity) | Why does everything fail on WUST? | Not geometry, not window length: physics no network models. | Exploratory |
| [08](experiments/08_new_machines) | Two more machines (SUT-STEL, MCC5-THU)? | LLM ahead, narrowly on SUT-STEL (53.4 vs 46.9 %), widely on MCC5 (67.0 vs 45.3 %), with many false alarms. | Done |
| [09](experiments/09_alarm_calibration) | What if every method's alarm is calibrated on healthy data? | False alarms fall from 48 % to 7.6 %, but most of the LLM's lead on new machines goes too. | Exploratory |
| [10](experiments/10_one_case) | Can the LLM repair the detector from **one** error? | Ball 2 → 42 % on CWRU, nothing broken; 57.7 % on new machines vs 35.7 % (gradient), 48.0 % (prototype). | Done |
| [11](experiments/11_generality) | Does the single-error result generalise (other faults, second LLM, stronger rivals, CIs)? | Yes for inner and outer race with both LLMs: 19/24 contrasts on CWRU and 24/24 on new machines favour the LLM. Ball is the weak case. | Done |
| [12](experiments/12_other_vendor) | And with an open model from another vendor? | Qwen3.8-27B meets all four hypotheses on race faults, with almost the same numbers as Opus and Sonnet. | Stage 1 (race faults) |
| [13](experiments/13_second_domain) | A second domain: broken rotor bars from motor current? | Physics network with no data: 1.00 on LIMAN-C once its threshold is set from healthy recordings. One error on the WEG motor: 0.80 (Opus) and 0.77 (Sonnet), above every rival, but the repair breaks eccentricity detection on MCC5. | Done (not yet in the paper) |
| [14](experiments/14_icu_alarms) | A third domain: ventricular-tachycardia alarms in intensive care? | Physiology network with no data: 0.77 balanced accuracy vs 0.80 for a CNN trained on 749 alarms (no significant difference); only 72 % sensitivity. | Part A done; part B did not pass its quick test |
| [15](experiments/15_rail_axlebox) | Railway axle-box bearings, one error from the workshop? | On the railway bench one error fixes every race fault (0.99–1.00); no transfer to WUST or Aalen. | **Provisional** |

![Transfer to another machine](docs/img/transferencia.png)

## How we make sure there is no cheating

- **Preregistration by commit.** Every protocol, network and weight edit was committed to this public repository *before* it was evaluated. `git log` keeps the real dates; frozen networks are stored with their SHA-256.
- **One evaluation.** If something is changed after seeing a result, it is published as a new version next to the old one, never in its place (see experiment 02, fit v1 vs v2).
- **Clean tests.** Test recordings nobody looked at until the final evaluation, plus machines published after the LLM's training cutoff (June 2026): HAUST-LDV, HS Aalen, WUST and SUT-STEL.
- **Same information for every method.** Every rival gets exactly the cases the LLM gets; gradient methods run with 5 seeds, and one of them is even allowed to choose its configuration by looking at the test.
- **Nothing is trained.** No gradients, optimisers, least squares, automated accuracy search or copying of examples into the weights. Every weight comes from a formula or from reasoning written in the code; each edit explains in its header what it saw, what it changes and why.
- **Full transcripts.** Agent runs (`experiments/*/runs/`) keep each sandbox and transcript.

## Reproduce

All evaluations run on a CPU. Python 3.13.

```bash
git clone https://github.com/RobertoVetere/t2w-llm-sweep && cd t2w-llm-sweep
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
bash scripts/get_data.sh                       # every public dataset into ./data (about 25 GB)
T2W_ONLY="cwru haust" bash scripts/get_data.sh  # or only some blocks
```

Each experiment folder has its protocol, the networks and edits, an evaluation script and a results file. The agents' work is already in the repository, so reproducing means re-running the evaluation:

| Experiment | Command (inside its folder) | Output |
|---|---|---|
| 01 | `python evaluate.py && python ft_experiment.py` | `results_*.json` |
| 02 | `for t in digits har fsdd; do python run_tasks.py $t; python run_residual.py $t; done` | `results_*.json` |
| 03 | *Actions → llm-sweep → Run workflow* (GitHub Actions) | `RESULTADOS.md` |
| 04 | `python report.py v1 && python final_eval.py && python final_eval_B.py` | `results_final*.json` |
| 05 | `python pilot_vit.py && python eval_haust.py` | `results_*.json` |
| 06–09 | `python eval_06.py` (and `eval_07.py`, `eval_08.py`, `eval_09.py`) | `results*.json` |
| 10 | `python eval_10.py` | `results*.json` |
| 11 | `python eval_11.py && python analyze_11.py` | `analysis.json` |
| 12 | `python eval_12.py && python analyze_12.py` | `analysis.json` |
| 13 | `python eval13A.py && python eval13C.py` | `resultsA.json`, `resultsC.json` |
| 14 | `python eval14A.py` | `resultsA.json` |
| 15 | `python eval15.py --provisional` | `results15_provisional.json` |

**Datasets.** CWRU Bearing Data Center, UCI HAR, Free Spoken Digit Dataset, VIT SpectraQuest, HAUST-LDV, HS Aalen 6314, WUST cylindrical roller bearings, SUT-STEL, MCC5-THU Motor, LIMAN-C, WEG drilled rotor bar, VTaC (PhysioNet), Noise Holter Database (PhysioNet) and the CITEF-UPM railway bearing database. All are public; each keeps its own licence, and `scripts/get_data.sh` records where every file comes from. Mendeley Data sometimes answers scripted downloads with a bot check: the script then lists the affected files in `data/FAILED.txt`, to download from the browser.

## Repository layout

```
experiments/NN_name/      one folder per experiment
  PROTOCOL*.md            preregistration (committed before the evaluation)
  *.py                    networks, data loaders, harness, evaluation
  edits/ or runs/         the LLM's weight edits, or each agent's sandbox and transcript
  RESULTADOS*.md, *.json  results
paper/                    paper in LaTeX and PDF, English and Spanish
docs/                     related work, extra results, figures
scripts/get_data.sh       downloads every dataset
requirements.txt          exact package versions
```

## Dates and provenance

Every claim can be dated from public records.

| Date (UTC) | Record | What it fixes |
|---|---|---|
| 5 Nov 2026 | Public GitHub repository created (first commit `c9e8b6a`) | Start of the project |
| 1 Dec 2026 | Zenodo [10.5281/zenodo.24713966](https://doi.org/10.5281/zenodo.24713966) | Experiments 01–04 |
| 2 Dec 2026, 21:46 | Zenodo [10.5281/zenodo.24762478](https://doi.org/10.5281/zenodo.24762478) | Experiments 05–11 and the single-error result |
| 7 Dec 2026 | Zenodo [10.5281/zenodo.24950205](https://doi.org/10.5281/zenodo.24950205) | Experiment 12 (Qwen3.8-27B) and the revised paper |

The concept DOI [10.5281/zenodo.24713965](https://doi.org/10.5281/zenodo.24713965) always resolves to the latest version.

## Related work

The closest work is **Weight-Space Programming** (MIT CSAIL, 2 Nov 2026), where a frontier model reads and edits the weights of a language model without gradients, mainly to *remove* unwanted behaviour. This project focuses on a different, practical setting: **condition monitoring**, where a deployed detector meets a new fault, and the repair must **add** a missing capability from one error, without breaking what works, and carry over to other machines, compared head-to-head with gradient methods given the same example. See the paper and [`docs/RELATED_WORK.md`](docs/RELATED_WORK.md).

## Limitations (read before citing)

- **Ball faults are the weak case.** On CWRU, Opus does not separate from the prototype patch, and one of five Sonnet agents broke the network.
- **With 20 cases the advantage fades.** A hand-run session ties gradient fine-tuning; an automated loop falls behind it on the same machine.
- **Alarm calibration matters.** Once every method's threshold is set from a healthy recording, much of the LLM's lead on new machines disappears; part of it was a threshold problem of the gradient methods.
- **Some machines defeat every method.** On WUST and HS Aalen, no network, written or trained, works well.
- **Repairs can have side effects elsewhere.** In experiment 13, the motor repair breaks eccentricity detection on another motor.
- **Contamination.** CWRU, HAR, FSDD and MCC5-THU predate the LLMs' training; four of the five new bearing machines were published after Claude's cutoff. Qwen's cutoff is not public, so the "unseen machine" guarantee applies to Claude only.
- **Experiments 13–15 are not yet in the paper, and experiment 15 is provisional** (15 second-iteration agents pending).
- Agents are asked, not forced, to stay inside their sandbox.

## Citation

```bibtex
@software{vetere2026written,
  author    = {Vetere, Roberto},
  title     = {Written, Not Trained: An {LLM} Repairs a Deployed Fault Detector from a Single Error,
               and the Repair Carries Over to New Machines},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24713965},
  url       = {https://github.com/RobertoVetere/t2w-llm-sweep}
}
```

See also [`CITATION.cff`](CITATION.cff).

## Use of AI

This is research about what LLMs can do, carried out with LLMs. The networks, weight edits and analyses were written by Claude Opus 5.5 and Claude Sonnet 5.5 (Anthropic) and by Qwen3.8-27B (Alibaba, open weights), in research sessions designed, directed and reviewed by the author. Every prompt and transcript is in the repository.

## Licence

Code and results: [MIT](LICENSE) © 2026 Roberto Vetere. Datasets are not redistributed here and keep their own licences.
