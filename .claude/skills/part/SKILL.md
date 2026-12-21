---
name: part
description: Plan a part or subpart of the project from notes/progress.md, with a learning task first, then build tasks split into mine and yours, and a check for done. Use when the user starts a session or asks what to do next.
argument-hint: "[part or subpart, e.g. 4 or 4.3; empty = next unticked]"
---

Plan the work for: $ARGUMENTS

The project is split into parts and subparts in `notes/progress.md`, done at the user's pace: one subpart on a busy day, several on a free one. There are no days.

1. Read `CLAUDE.md`, `notes/progress.md`, `notes/plan.md` and the latest entry in `notes/log.md`.
   - Empty argument: start at the first unticked subpart.
   - A part number (`4`): its first unticked subpart.
   - A subpart (`4.3`): that one. If an earlier subpart it depends on is unticked, say so first.
2. Give the plan in this shape, and keep it short:
   - **Now:** the subpart, and what is ticked so far in this part.
   - **Learn first** (only for a "Learn" subpart, 20–40 min): one specific paper section, doc page or concept, and what to look for in it.
   - **Mine:** the CORE task, with the file and functions.
   - **Yours:** the plumbing for Claude, if any.
   - **Run:** which notebook and section, if any.
   - **Done when:** 1–3 checks that can be verified.
   - **Next:** the following subpart, so the user can carry on if they have time.
3. For a Learn subpart, wait for the user to finish, then check their understanding with questions, **one at a time**. Each question must be self-contained: give every number and definition it needs.
4. Never do a "mine" task. Tick a box in `notes/progress.md` only when its check has passed, using output the user pasted.

**Every session:** save each question you ask to test the user's understanding to `notes/revision.md`, using the format at the top of that file, with IDs `P<part>.<number>`. Do this once the topic is finished, not while the question is still open.

**Part 9: shipping mode.** No new features or experiments. Check that `results/` is complete and committed, then follow the `ship-project` skill.
