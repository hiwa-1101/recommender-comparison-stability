# Decision rules and outcomes

The rules were entered in a dated research log before the runs they decide. This file is an English summary of that log, written on 23 December 2026, after the results were known. The exact conditions are also in the header of each script. All conditions on differences in mean squared error (MSE) use a 95% bootstrap over users unless stated otherwise.

| Step | Script | Rules fixed | SHA-256 of the script |
|---|---|---|---|
| R3, corrected rerun | `r3_clean.py` | 22 Dec 2026 | not locked |
| R4, gated correction | `r4_rehearsal.py` | 22 Dec 2026 | `961247a46667d73dc07ff4913e2b93b667e9794457844a5694f3e15052f9dc24` |
| R5, last version of the correction | `r5_contrast.py` | 23 Dec 2026 | `bede2ae0656f63b06bb4eb40e58af946e7c97410d3d11d7af26fedf525c1e372` |
| Blind test | `b_blind.py` | 23 Dec 2026, before download | `07209d34ae473bf913f93033f3047e1ea2bc7798ee7a836fdf8822e8f9199961` |
| Tables (exploratory) | `c_tables.py` | 23 Dec 2026, after the blind test | `679a406bc7ca117e06ea3ddd2b8ab49450c42da7e7a9e04b9a371e820bd822ed` |
| Two-way intervals | `c_twoway.py` | 23 Dec 2026, after the tables | `a083bbbc746af9edd8e6f84d3699f58744b9eab9ebd4ee454305519468d1e15c` |

## R4 and R5: gated level corrections

Both act only when past deployments put the probability of harm at 10% or less. To reach a final evaluation, each had to pass an entry condition on nine development targets.

- **R4** had to correct in at least two targets, improve on AC there, and beat LAST on average. It never acted. **Rejected.**
- **R5** had to (D1) correct in at least two targets and improve on AC there, (D2) beat LAST on average, and (D3) beat AC+P on average. D1 and D2 held. D3 failed (+0.0027). **Rejected**, with no further version.

The planned final evaluation of R4 and R5 was never run. Kindle Store, reserved for it, was not opened.

## Blind test: Movies and TV, and Google Local (Alabama)

One run, no second run, no third dataset. Three deployments per dataset (s = 0, 1, 2).

| Claim | Condition | Outcome |
|---|---|---|
| H1: SC is worse than AC for newcomers | upper limit of AC - SC on newcomers below 0 at all three deployments, in each dataset | **failed** in both (2 of 3 each) |
| H2: the newcomer contrast N - O is steadier than the common error S | sd(N - O) < sd(S) over nine deployments, in each dataset | held in both (0.022 vs 0.068; 0.020 vs 0.025) |
| H3: LAST is not a reliable correction | upper limit of LAST - AC not below 0 at one or more deployments, in each dataset | held in both (worse at 6 of 6) |
| H4: AC+P helps | mean of AC+P - AC below 0 over six deployments, and upper limit below 0 in at least four | **failed** (mean +0.0017; 2 of 6) |

## Tables: how often results reverse

Exploratory. The reversals were noticed in the output of the blind test; the definitions were then fixed before the tables were computed. They are listed in the header of `c_tables.py` and in Section 4.3 of the paper.

Outcome: 16 of 25 dataset-comparison cells are significant in both directions (8 of 25 under the strict rule), and 22 of 49 significant results are not repeated at the next deployment.

## Two-way intervals

Fixed before the run: the claim that significant results reverse stands if LAST - AC still reverses in at least two datasets when items are resampled as well as users; it is weakened if it reverses in one, and dropped if in none.

Outcome: it reverses in three (Video Games, Toys and Games, CDs and Vinyl). **The claim stands.** Over the three comparisons covered, 8 of 15 cells reverse, against 11 with users alone. AC - SC and AC3 - AC are not covered, because their predictions had not been stored.
