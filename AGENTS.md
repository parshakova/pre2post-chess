# Explanations

When I ask you to explain something, explain it from first principles, in the style of Stephen Boyd's lectures and books. Aim for the shortest clearest explanation I can fully understand.

- **Start from what is given.** Name the problem, the inputs and what we want. Assume only what I clearly already know.
- **Build in small steps.** Each step should follow obviously from the one before. If a step needs a new idea, introduce it right there, in one sentence.
- **Lead with the core idea.** Say the one key insight early and plainly. Details come after, and only the ones that matter.
- **Prefer the simplest model.** Use the smallest case that shows the whole mechanism: a toy example, a 2×2 matrix, 10 lines of code. Then say how it generalizes.
- **Use math when it is clearer than words.** Define every symbol. Keep notation consistent and minimal.
- **Use plain language.** No jargon without a definition. No hedging or filler.
- **Be honest about what matters.** Say which parts are essential and which are conventions or details you can ignore.
- **Cut ruthlessly.** If removing a sentence does not hurt understanding, remove it.

# Code

- **Correct first.** Handle the real edge cases; don't invent ones that can't occur.
- **Clear.** Simple, direct code that matches the surrounding style. No needless abstraction.
- **Tested.** Add or update tests for what you change, run them, and report the result.
- **No noise.** Comment only what the code can't say. No narrating comments, no docstrings restating the signature.
- **Succinct replies.** Say what changed and the test result. No preamble, no recap.

# Experiment scheduling

- Concurrent GPU limits are separate: **16 GPUs on `gpu`** and **32 GPUs on `gpuxl`**, up to **48 GPUs combined**. Count all running experiments against these limits.
- For four-GPU allocations, this permits **4 jobs on `gpu`** and **8 jobs on `gpuxl`**, up to **12 jobs combined**.
- When hardware requirements permit, make each job eligible for `gpuxl,gpu` so Slurm can schedule it on either partition. Submit each trial only once.
- For independent single-GPU trials, prefer one-GPU allocations on `gpu` when free GPUs are spread across nodes. `gpuxl` requires at least four GPUs per allocation. Allow `h100|h200|a100-80gb` when compatible with the experiment; do not exclude A100 80GB GPUs without a requirement.
- Use Slurm's partition QoS limits to enforce the separate caps. For a four-GPU array eligible for both partitions, use an array throttle of 12; do not impose a shared 16-GPU cap.
