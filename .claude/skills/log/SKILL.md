---
name: log
description: Append a summary of today's work session to notes/log.md and suggest one concept to review tomorrow. Use at the end of a work session.
---

Log today's session.

1. Gather what happened from this conversation, `git log` and `git diff` since the last entry in `notes/log.md`, and new files in `results/`.
2. Ask the user one question: "What's the main thing you learned today, in your own words?" Use their answer under "What I learned". If they skip it, write "(not filled in)" rather than making something up.
3. Append an entry to the end of `notes/log.md` using the template at the top of that file: what was built, why, what broke, what I learned, open questions. If today already has an entry, add to it. Never rewrite older entries.
4. Keep it factual. Say who wrote what (me or Claude). Record failures and unfinished work. Give the `results/` file name next to any number.
5. Suggest **one** concept to review tomorrow, with a reason taken from today's work, and add it to the entry.
6. Check that every quiz or understanding question from this session is in `notes/revision.md`, and add any that are missing in that file's format.
7. Show the entry. Don't commit unless asked.
