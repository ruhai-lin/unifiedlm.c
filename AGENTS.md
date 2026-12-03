# AGENTS.md

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

---

## 5. Repository Conventions (unifiedlm.c)

- **Flat layout, like llama2.c / gdn.c.** Training, sampling, export and inference live as single files in the repository root (`model.py`, `kernel.py`, `train.py`, `sample.py`, `export.py`, `run.c`, one module per dataset such as `tinystories.py` / `fineweb.py` / `climbmix.py`). Evaluation scripts go in `eval/`, documents in `docs/`.
- **`model.py` holds exactly one standard model, with no switches.** No mode flags, alternative address functions or ablation branches. Variants and ablations live in the tracked `research/` directory until they win; then they replace the standard model.
- **No config files.** Per-scale settings (sizes, hyperparameters, learning rates) and copy-paste training commands are written in `docs/models.md`; `train.py` defaults are the 15M model.
- **`research/` is tracked research code** (agreed 2026-12-03): model variants, experiment trainers and configs, diagnostics, evaluation of research questions, and the record of what each experiment ran. Every run writes a manifest with the git commit it ran from, so each result can be reproduced. `scripts/` stays for throwaway exploration only.
- **`references/` and `scripts/` are gitignored development scaffolding.** Upstream and baseline repositories are cloned into `references/`, and baselines are trained and evaluated there with their own code. `data/` and `outputs/` are gitignored as well.
- **One operator, three implementations that must agree.** `kernel.py` (Triton, training), `UnifiedBlock.step` / `UnifiedLM.forward_recurrent` (PyTorch, token by token) and `run.c` (C inference) compute the same block; the pure PyTorch reference forms live in `test_all.py`. Any change to the model is mirrored in all of them and in `export.py`, and `make test` must pass.
- **Align before restructuring.** Changes to the repository layout or these conventions are discussed first, not made in passing.
