---
name: quiz
description: Run a 5-question interview-style quiz on the current topic, one question at a time with grading, and record weak areas. Use when the user wants to be quizzed or tested.
argument-hint: "[optional topic]"
---

Quiz the user. Topic, if given: $ARGUMENTS

1. If no topic was given, read `notes/log.md` (latest entry) and `notes/progress.md` to work out the current part. Read `notes/learning.md` and lean towards low-confidence concepts. Say the topic in one line.
2. Plan 5 questions, getting harder. Include at least one of each:
   - conceptual
   - systems/performance, such as working out KV cache size from the model config
   - "what would break if…", based on this project's actual code
3. Ask **one** question, then stop and wait. Never show the next question or any answer early.
4. Grade each answer from 0 to 2 (wrong / partial / solid). Say what was right, what was missing, and give a short model answer. Be honest: do not give full marks for a vague answer. Then ask the next one.
   - If the answer would reveal how to write an unfinished `TODO(human)`, explain the concept and not the code.
5. After question 5, give the score out of 10 and the weak areas with one thing to review for each.
6. Save all 5 questions to `notes/revision.md`, using the format at the top of that file: the full question (IDs `P<part>.<number>`), the user's answer uncorrected, then the correct answer with its worked example inside `<details>`. If the quiz stops early, save the questions asked so far.
7. Append to the "Quiz history" section of `notes/learning.md`: date, topic, score, weak areas. Offer to update the confidence numbers, and change them only if the user agrees.
