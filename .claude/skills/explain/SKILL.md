---
name: explain
description: Explain a file or function from this project line by line for a learner, then test understanding with 3 questions. Use when the user asks to explain, walk through or understand code.
argument-hint: "[file or file:function]"
---

Explain this code to a learner: $ARGUMENTS

If no target is given, ask which file or function.

1. Read the target and the code that calls it. Explain the real code, not a remembered version.
2. Start with one or two sentences: what it does and where it sits in the engine.
3. Walk through it in order, in small groups of lines. For each group cover:
   - **What** it does, with tensor shapes wherever a tensor changes.
   - **Why** it is built this way.
   - **Alternatives**, and why they weren't chosen, where a real choice was made.
   - **Performance**: copies, GPU syncs, memory, how the cost grows.
   Group trivial lines together. Use a tiny worked example for any indexing.
4. If the target contains an unfinished `TODO(human)`, explain the contract and the problem to solve. Do not give or sketch the implementation.
5. Finish with 3 questions: one on what it does, one on performance, one "what would break if…". Then stop and wait.
6. When the user answers, mark each one correct, partly correct or wrong, and explain the gap. Suggest adding weak concepts to `notes/learning.md`.
7. Save the questions to `notes/revision.md`, using the format at the top of that file: the full question, the user's answer uncorrected, then the correct answer with its worked example inside `<details>`.

State a performance number only if it comes from a file in `results/`, and name the file.
