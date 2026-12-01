---
name: stryktips-blueprint
description: Builds and reduces a Stryktipset/Europatipset ticket with the blueprint rules from a coupon screenshot in ./inbox/, and logs results. Use when the user writes "run blueprint reduction, stake 250" or "kör blueprint reducering, insats 250" (with optional people, profile, lock, tolerance, pot/turnover, target, simulate), "result <id|latest>" with an outcome or screenshot, or asks for the summary.
---

# Stryktips blueprint

There are two agents: **coupon-reader** (screenshot → lapp.csv) and **ticket-builder** (lapp.csv → reduced ticket).
All calculations happen in `engine/blueprint.py`. Do not change `engine/rules.py` `PARAM` or `docs/METHOD.md`
unless the user decides on a rule change. Python: `.venv/bin/python` from the repository root.

## A. "run blueprint reduction, stake <kr> [...]"

### 0. Parse the command
| Option | Flag | Default |
|---|---|---|
| stake / insats <kr> | `--stake` | **missing: ask the user and wait** |
| people / personer <n> | `--people` | 1 |
| profile mal_underdog / standard / hybrid | `--profile` | `mal_underdog` |
| lock / lås <match>:<sign> (repeatable) | `--lock 13:1` | none |
| tolerance <percent> | `--tolerance` | 10 |
| pot <kr>, turnover / omsättning <kr> | `--pot`, `--turnover` | none (a pot requires turnover) |
| target / mål <kr>, or target alone / mål ensam | `--target 100000` / `--target ensam` | median public odds of the frame |
| simulate / simulera (the ticket is not played) | `--simulate` | off |

- Rewrite amounts such as "13 Mkr" or "1,5 milj" in kronor.
- A "jackpot" is taken as the whole 13-right pot. Say so in the reply.

### 1. Image and directory
- Use the most recently modified image (png, jpg, jpeg, heic) in `./inbox/`. If the inbox is empty, say so and stop.
- `.venv/bin/python engine/blueprint.py new` creates `tickets/<today>_<NNN>` and prints the path.

### 2. Reading the coupon
Start the **coupon-reader** agent with the image path and the directory. Show the user the table it returns.
- `STATUS: FLAGS`, or any unread values: stop and ask the user. Continue only with corrected values or after
  the user says the flag is wrong.
- `STATUS: OK`: continue.

### 2b. Pot and turnover (ask at most once)
- If they are in the command, use them, with `--pot-source "command"`.
- Otherwise use what the reader found in `spelinfo.json`.
- If turnover is still missing, ask once: "Pot and turnover are not visible. Give `turnover <kr>` (and optionally
  `pot <kr>`), or leave it empty to use the regression."
- If the answer is empty, run without them. The conditions do not depend on them unless the target is given
  in kronor or as `ensam`.

### 3. Building the ticket
Start the **ticket-builder** agent with the directory, all options and the command text verbatim.
- `STATUS: OK`: print reducering.md **verbatim**, followed by the directory. Do not show the paper tickets.
- `STATUS: STOP`: show the explanation. No ticket is played.
- `STATUS: ERROR`: show the error and debug it. Never invent numbers.

### 4. Move the image
When done, `mv` the image from the inbox into the ticket directory under its original name.

## B. "result <id|latest>" with a screenshot or an outcome
1. Take the newest image in `./results_inbox/`, or one attached in chat. Read the 13 outcome signs and, if
   shown, the payout per row for 13/12/11/10 right. Use the same method as the reader: crop and read at full
   resolution, never guess. Confirm anything uncertain with the user.
2. Run `.venv/bin/python engine/blueprint.py result <id|latest> --outcome <13 signs> [--payout 13=..,12=..,11=..,10=..]`.
   It scores the played ticket and both paper tickets and appends one row to:
   - `tickets/forward_test.csv` for the default profile
   - `tickets/other_tickets.csv` for other profiles
   - `tickets/simulated.csv` for simulated tickets
3. Reply briefly: number right, winnings, and whether the outcome was inside the frame and among the kept rows.
   Move the screenshot into the ticket directory.
4. Draw no conclusions about the method before 20 logged rounds.

## C. Summary (only when asked)
`.venv/bin/python engine/blueprint.py summary`. With fewer than 20 rounds, say that the data is not enough for
conclusions.
