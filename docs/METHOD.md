# Method

This document describes the blueprint rules, the reduction profiles and the decisions behind them.
The rules were distilled from an analysis of real, large reduced systems. They describe **how a ticket is built**,
not that building it this way is profitable. That is what the forward test is for.

## Terms

| Term | Meaning |
|---|---|
| *p* | Probability of a sign after removing the bookmaker margin with Shin's method (`stryk.devig_shin`). |
| *streck* | The share of the public that picked the sign (public pick %). |
| *vq* | Value ratio `p / streck`. Above 1: the public under-backs the sign. |
| Odds favourite | The sign with the lowest odds in a match. |
| Frame (*grundrad*, *ram*) | The signs played per match before reduction. Spike = 1 sign, half = 2, full = 3. |
| Public odds (*folkodds*) | `1 / Π streck` over a row: a proxy for how many others hold the same row. |

## Blueprint rules (parameters in `engine/rules.py`, `PARAM`)

| # | Rule | Parameters |
|---|---|---|
| R1 | **Size:** at most 20 000 rows. Small stakes are handled by resizing the frame (below). | `max_rader = 20000` |
| R2 | **Spikes:** spike odds favourites with p ≥ 0.65; top up to 2 spikes among odds favourites with p ≥ 0.45, highest vq first; at most 3. | `spik_p_min = 0.65`, `spik_antal = 2`, `spik_fyll_p_min = 0.45`, `spik_max = 3` |
| R3 | **Frame:** hedge the other matches fully, with at most 1 half-hedge. The half-hedge removes the match's lowest-vq sign, if that is below 0.80. | `halv_max = 1`, `halv_vq_max = 0.80` |
| R4 | **What gets coloured:** the odds favourite in each hedged match, plus under-backed underdogs (1 or 2, not X, vq ≥ 1.20). Draws stay uncoloured. | `underdog_vq_min = 1.20`, `underdog_max = 3` |
| R5 | **Groups of similar signs:** 2–4 signs per group with close probabilities. Three favourite groups in p order plus optional underdog groups; at most four groups (blue, yellow, red, green). | `favorit_grupper = 3`, `grupp_storlek = (2, 4)` |
| R6 | **Conditions:** each favourite group's interval contains its most likely number of hits. | |
| R7 | **Reduction:** roughly 85–95 % of the frame is removed. | `R_MIN, R_MAX = 0.85, 0.95` |
| R8 | **Check, not choice:** the finished ticket's hit efficiency and value are reported, not optimised. | `rules.betygsatt` |

Only 13-match coupons are supported (Stryktipset, Europatipset).

## Resizing the frame to the stake

After R2/R3 the frame is grown or shrunk one step at a time until its size is about `stake / (1 − r)`, with
r between 0.85 and 0.95. A shrink step is a spike on the odds favourite or a half-hedge that removes the lowest-vq sign.

**Spike ordering (decision 2026-11-25).** Shrink steps are chosen in value order:
1. odds favourites with vq ≥ 1.0
2. odds favourites with vq 0.90–1.0
3. all other spikes, and half-hedges

Within a tier, the step that loses the least probability per removed row wins. R2 is unchanged.

Rationale: in a pool, the expected value of a spike is roughly `p / streck = vq`. Spiking over-backed favourites
lowers the payout even when the spike comes in. The price is a lower chance of 13 and of ≥ 10 right.

The previous ordering, least probability loss regardless of value, is still computed **on paper** every round
(`papper_gammal_ram.md`, logged in the `gammalram_*` columns).

## Reduction profiles

| Profile | Groups | Objective |
|---|---|---|
| `mal_underdog` (default) | Favourite groups (R4/R5) plus up to 2 groups of under-backed underdogs (1/2, vq > 1.10, 2–4 signs with similar p). Underdog groups get free intervals. | P(outcome among kept rows whose public odds ≥ target) |
| `standard` | R4/R5 groups, all intervals around the most likely count | same |
| `hybrid` | R4/R5 groups | Σ Πp / Πstreck^0.8, or the co-winner model when turnover is given |

**Target** (*mål*). The default is the median public odds over the frame's rows: rows below it count as zero
when choosing conditions. It does not filter rows, so the row count still matches reducering.se.
`--target <kr>` uses the estimated 13-right payout when pot and turnover are given, and public odds otherwise.
`--target ensam` means "expected co-winners below 1", which is public odds above turnover.

**Search.** For each combination of "at least a, at most b" per group, the number of rows and the objective
come from a histogram of group hit counts over the frame. The best objective with cost within
`[stake − tolerance, stake]` is chosen, and the cost never goes over the stake. If nothing fits, the frame is
resized one step, at most 3 times, before stopping with the nearest options below and above.

**Paper profile.** When `mal_underdog` is played, `standard` is computed on the same frame and target.

## Payout model

- **With turnover:** the 13-right pot is 26 % of turnover, or a jackpot given as the whole pot. Co-winners per
  row are Poisson with mean `turnover × share of public rows equal to it`, which gives the expected payout per
  row (`stryk.Model`).
- **Without turnover:** `ln(payout13) = 1.45 − 0.80 · ln(Π streck)`, a regression fitted on 5 rounds. It is
  rough: the uncertainty is about a factor of 1.6.

## Forward test

- `result` logs every played ticket together with its two paper alternatives. Unplayed rounds can be built
  with `--simulate` and are logged separately.
- No conclusions before 20 logged rounds.
- Rule changes are dated here, and the logs record which spike ordering each ticket used.
