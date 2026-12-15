# Loop 1 lite results

`scripts/run_loop1_lite.py` writes `loop1_results.json` here.

The `loop1_results.json` that used to be committed in this folder was removed
because it was not a real result. Its "best genome" (score 0.76) had a system
prompt that was the teacher's chat reply ("Could you share the current system
prompt you want to optimize?") rather than a prompt. The old lite script stored
any non-JSON teacher reply as the new system prompt, and the keyword-based
score still rewarded it because the tool instructions and reasoning scaffold
were unchanged.

Teacher mutations are now checked by
`src/loop1_gepa/mutation_validation.py`, and a rejected reply keeps the parent
genome. Rerun the script to produce a new result.
