# stryktips-blueprint

A small, opinionated toolkit for building **reduced Stryktipset / Europatipset systems** with Claude Code.
Take a screenshot of the coupon, type one line, and get back a ready-to-enter reduced ticket
(colour groups with min/max conditions) plus an honest log of how it went afterwards.

It is a hobby project. It does not make money by itself, and nothing here is betting advice.

---

## The short version

**Stryktipset** is a Swedish football pool. Every week there are 13 matches, and you guess 1 (home win),
X (draw) or 2 (away win) for each one. A row costs 1 kr. Get all 13 right and you share the top prize pool
with everyone else who did, so the payout depends on **how many other people picked the same row**.
Europatipset works the same way with other matches.

Covering many outcomes gets expensive quickly: hedge every match fully and you need 3¹³ = 1 594 323 rows.
So you do two things:

1. **Pick a frame.** "Spike" (lock) a few matches you are confident about to one sign, and hedge the rest
   with two or three signs. That is the *frame* (grundrad).
2. **Reduce it.** Instead of playing every row in the frame, you add rules such as
   *"at least one of these three upsets must happen"* or *"at most two of these four favourites win"*.
   Rows that break a rule are dropped. A frame of 4 000 rows might become 250. The rules are entered as
   colour groups with min/max counts on sites like reducering.se.

**The idea in this repo:** the pool is played against other people, not against the bookmaker. The public
over-backs favourites, so a favourite that wins at 60 % but is picked by 75 % of the public is a bad spike:
even when it comes in, everyone else has it too. The blueprint therefore leans towards signs the public
under-backs compared with the odds, and towards rows that pay well if they hit.

You give it a screenshot and a stake. It gives you the frame, the colour groups and the conditions.

---

## How it works (a bit more technical)

```
coupon screenshot ──► coupon-reader agent ──► lapp.csv (odds + public %) ──► ticket-builder agent ──► reducering.md
                      crop + read, never guess    validated                  engine/blueprint.py      frame, groups, min/max
```

**1. Reading the coupon** (`.claude/agents/coupon-reader.md`)
- Crops the screenshot with PIL and reads odds and public pick percentages ("streck") for each match. It never guesses.
- Validates that each match's picks sum to 100 ± 1 and that the bookmaker overround Σ1/odds is between 1.00 and 1.15.

**2. Probabilities and value**
- Odds are turned into fair probabilities *p* with Shin's method, which removes the bookmaker margin.
- **Value ratio** `vq = p / streck`. Above 1 means the public under-backs the sign.
- **Public odds** of a row are `1 / Π streck`, a proxy for how many others hold the same row.

**3. The frame** (rules R1–R3 in [docs/METHOD.md](docs/METHOD.md))
- Spike strong favourites (p ≥ 0.65), add up to one half-hedge that removes the most over-backed sign,
  and fully hedge the rest.
- Then resize the frame to the stake, so that the reduction removes 85–95 % of it. Extra spikes are chosen
  in **value order**:
  1. favourites with vq ≥ 1.0
  2. favourites with vq 0.90–1.0
  3. the rest, last

  Within each tier, the spike that loses the least probability is chosen.

**4. Colour groups** (R4–R5)
- Up to four groups (blue, yellow, red, green): favourites with similar probability grouped together,
  plus up to two groups of under-backed underdogs.

**5. Conditions: an exhaustive search**
- For every frame row the engine counts hits per group. A histogram over those counts gives, for every
  combination of "at least a, at most b" per group, the exact number of rows kept and the value of the
  objective.
- The objective is the probability that the real outcome is among the kept rows whose public odds are
  above a target, by default the median of the frame. Low-paying rows count as zero.
- The best combination with a cost inside `[stake − tolerance, stake]` wins. It never goes over the stake.

**6. Verification**
- The kept rows are recomputed independently from the frame and conditions, and must match exactly.
- The output lists the conditions in the field order used by reducering.se, so you can type the ticket in
  by hand and check that the row count matches.

**7. Payout model**
- With pot and turnover given, a co-winner model (Poisson over the public's row distribution) estimates the
  13-right payout per row. Without them, a simple regression on public odds is used instead.

**8. Forward test**
- Every ticket is logged with its pre-match probabilities. After the round, `result` scores it against the real
  outcome and payouts.
- Two alternative tickets are computed **on paper** every round, on the same coupon, as a comparison:
  - another reduction profile
  - the old spike ordering
- Rounds you don't play can be built with `--simulate` and are logged separately.

---

## Using it

Requirements: Python 3.10+ and [Claude Code](https://claude.com/claude-code).

```sh
git clone https://github.com/Marblo00/stryktips-blueprint
cd stryktips-blueprint
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
claude
```

Then, inside Claude Code:

1. Put a coupon screenshot in `inbox/`. It must show the odds and the public pick % for all 13 matches.
2. Type `kör blueprint reducering, insats 250` or `run blueprint reduction, stake 250`.
   Optional additions:
   - `people 3`
   - `lock 13:1`
   - `tolerance 5`
   - `pot 13000000 turnover 26000000`
   - `target 100000` or `target alone`
   - `simulate`
3. Enter the ticket in reducering.se and check that the row count matches.
4. After the round, drop a result screenshot in `results_inbox/` and type `result latest`.
   To see the overall picture, type `summary`.

The engine also works without Claude Code:

```sh
.venv/bin/python engine/blueprint.py new                         # -> tickets/2026-12-01_001
# fill tickets/2026-12-01_001/lapp.csv (see examples/lapp.csv)
.venv/bin/python engine/blueprint.py check tickets/2026-12-01_001
.venv/bin/python engine/blueprint.py build tickets/2026-12-01_001 --stake 250 --pot 13000000 --turnover 26000000
.venv/bin/python engine/blueprint.py result latest --outcome X212X21X11X2X --payout 13=0,12=0,11=0,10=0
.venv/bin/python engine/blueprint.py summary
```

The ticket output and the code comments are in Swedish, because the ticket is entered into a Swedish site.
The commands and flags have English names, and the original Swedish ones still work.

`engine/stryk.py` also runs on its own as an expected-value model for whole systems:
`python engine/stryk.py input.csv`, configured in `engine/config.json`.

## Repository layout

| Path | What |
|---|---|
| `engine/blueprint.py` | CLI: new / check / build / result / summary |
| `engine/rules.py` | The blueprint rules (R1–R8) and ticket scoring |
| `engine/stryk.py` | Shin de-vig, exact hit distributions, co-winner payout model, EV tools |
| `engine/conditions.py` | Row filter for colour, 1X2, points and total-odds conditions |
| `engine/config.json` | Pool parameters: payout share, prize-group shares, minimum payout |
| `.claude/skills/stryktips-blueprint/` | The Claude Code skill that runs the whole flow |
| `.claude/agents/` | `coupon-reader` (screenshot → csv) and `ticket-builder` (csv → ticket) |
| `docs/METHOD.md` | The rules, the profiles and the decisions behind them |
| `examples/lapp.csv` | An example coupon |

Your own tickets, screenshots and logs go to `tickets/`, `inbox/` and `results_inbox/`, which are git-ignored.

## Honest caveats

- The pool pays back less than it takes in, so on average you lose money, whatever the method.
- The rules have not been validated against real outcomes yet. That is what the forward test is for, and it
  needs at least 20 rounds before anything can be concluded.
- The prize-group shares in `config.json` come from third-party sources. The Europatipset 12-right share is
  marked as uncertain.

## License

MIT
