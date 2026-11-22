@AGENTS.md

## Notes for Claude Code

- The user writes in French; answer in French. Code, comments, commit messages
  and docs in the repo stay in English.
- Model split for this project: the main thread does the core work (kernel
  design, numerics, quantised data layouts, fusion, performance analysis). Delegate
  to subagents only well-specified peripheral work (driver bindings, GGUF loader,
  tokenizer, server, bench scripts, reading large reference code bases), and give
  them a pass/fail check from the validation harness as their definition of done.
  Do not delegate kernel writing through a prose spec: the details are the work.
- Scratch files, downloads and profiling dumps go in the session scratchpad, not
  in the repo.
- Before any GPU run, state the expected peak VRAM and check `nvidia-smi`. See
  "Machine safety" above; the 22 GiB limit is not negotiable.
- When a number is measured, write down the conditions (clock, temperature,
  context, commit). When it is estimated, say so.
