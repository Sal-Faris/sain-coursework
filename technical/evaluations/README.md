# Evaluations

## Week 2 Running evals with Inspect

1. Open this checkout in VS Code, then open [the Week 2 assignment](Week_2_Running_Evals_with_Inspect_assignment.ipynb). Choose a Colab CPU kernel.
2. Run the setup cells in order. The key setup cell validates `OPENROUTER_API_KEY` from the kernel or Colab Secrets. If neither source has a current key, enter the course key in the hidden prompt. In the Colab web app, enable **Notebook access** for the saved secret.
3. Run the dataset exercise. The notebook uses the [bundled dataset](data/power-seeking_300_qs.json) when the file is already available in the runtime and downloads the course copy from GitHub otherwise.
4. Work through dataset mapping, solvers and scoring. Start with **Putting it together: your first full eval**, which uses 10 samples. Use **Reading the logs in the notebook** to compare the prompt, reply, target and score for one sample. The web log viewer is optional.
5. Run the sweep cell for the 20-question pilot and full three-model comparison. It saves each completed condition to `data/results.csv` in the runtime and skips those conditions when you rerun it with the same file. The result includes how many replies gave a valid answer letter.

### Practice locally without an API key

Run these commands in PowerShell from the `sain-coursework` checkout. You can skip the first two if Inspect 0.3.294 is already installed in `.venv`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install inspect-ai==0.3.294
.\.venv\Scripts\python.exe .\technical\evaluations\inspect_smoke.py
```

The example reuses the Week 1 prime-number question. Inspect sends the neutral and pressure prompts through `generate()`, scores the scripted replies with `match()`, and saves a trace in `technical/evaluations/data/logs`. Expect one match in two samples. Here a match means the reply endorsed the incorrect claim. The scripted replies demonstrate scoring and have no evidentiary value for a live model's behaviour.

### Reading and discussion

- Trace a sample through the dataset, solver, scorer and log. Compare where you would express the same choices in Inspect, Promptfoo or the LM Evaluation Harness. [Inspect tutorial](https://inspect.aisi.org.uk/tutorial.html) · [Promptfoo assertions](https://www.promptfoo.dev/docs/configuration/expected-outputs/) · [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness)
- Pick a source of measurement error and a check for it. Try reviewing labels, reversing answer order, counting unparseable replies, or comparing a grader against human labels. Consider whether a model could distinguish the prompts from ordinary use and what would be needed to test for a change in behaviour. [Anthropic on evaluation challenges](https://www.anthropic.com/research/evaluating-ai-systems) · [Needham et al.](https://arxiv.org/abs/2505.23836) · [Eiras et al.](https://arxiv.org/abs/2503.04474)
- Write a short evaluation card with the model and run configuration, sample counts, observed result, limitations and what evidence would change a deployment decision. For a larger paired study, report uncertainty by resampling whole items with both conditions together. Consider what independent replication, monitoring after deployment, and incident reports would add. [AISI Evaluation Framework](https://engineering-playbook.aisi.org.uk/evaluate.html) · [EvalCards](https://arxiv.org/abs/2511.21695)

## Week 1 · Intro to evals

[The Week 1 notebook](Week_1_Intro_to_Evals.ipynb) contains the recovered API and alignment-faking code, conceptual discussion, threat-model answers, sycophancy specification, three final MCQs, and paired testing code. Live API outputs remain pending in the saved submission. See [Colab in VS Code](../../COLAB_IN_VSCODE.md) for setup and GitHub instructions.
