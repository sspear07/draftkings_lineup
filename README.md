# DraftKings NFL Classic Optimizer (10-Person League)

Optimizes a 9-player DraftKings NFL Classic lineup (`$50,000` salary cap: `1 QB, 2 RB, 3 WR, 1 TE, 1 FLEX, 1 DST`) for a 10-person weekly friends' league.

## How it works

1. **Exact MILP Solver (`scipy.optimize.milp`):** Generates top candidate lineups enforcing DraftKings salary/roster constraints plus DFS best practices:
   - **Automatic Injury Filtering:** Excludes players marked `IR`, `OUT`, `SUSP`, `NFI`, or `PUP` in `DKSalaries.csv` (while flagging `Q` players).
   - **QB + Pass Catcher Stack:** Requires at least 1 `WR`/`TE` from your QB's team (`--stack-qb 1` by default).
   - **No Opposing DST:** Prevents rostering offensive players facing your own DST.
   - **Optional Game Bring-Back:** `--bring-back` requires an opposing `RB`/`WR`/`TE` in your QB's game.
   - **Late-Swap FLEX:** Automatically places your latest-kickoff eligible `RB`/`WR`/`TE` in the `FLEX` slot.
2. **Sleeper Projections + Vegas Lines:**
   - Automatically fetches weekly NFL stat projections from Sleeper's free API (`sleeper_projections.csv`) and converts them to DraftKings PPR scoring.
   - Automatically reads `THE_ODDS_API_KEY` from `.env` (if present) to pull live Vegas spreads and game totals from [The Odds API](https://the-odds-api.com/).
3. **10-Person League Monte Carlo Simulation:** Simulates thousands of correlated NFL game weeks (game-level, team-level, and individual player shocks) and picks the lineup with the **highest 1st-place win probability** against 9 simulated league opponents.
4. **DraftKings Upload CSV:** Exports `optimal_lineup.csv` in DraftKings' upload format (`QB,RB,RB,WR,WR,WR,TE,FLEX,DST`).

## Setup (One Time)

Create a `.env` file in this folder with your free Odds API key (optional, for Vegas line adjustments):
```env
THE_ODDS_API_KEY=your_api_key_here
```

## Weekly Workflow

### Step 1: Export Salaries
1. Open your weekly contest on DraftKings -> **Draft / Edit Lineup**.
2. Click **Export to CSV** and save over `DKSalaries.csv` in this folder.

### Step 2: Run the Optimizer
```powershell
python dk_optimizer.py
```

With no arguments, it automatically:
- Reads `DKSalaries.csv` from this folder
- Fetches weekly projections from Sleeper (falls back to DraftKings `AvgPointsPerGame` if offline)
- Loads `THE_ODDS_API_KEY` from `.env` for live Vegas spreads and totals
- Prints the top 3 lineups and saves the #1 lineup to `optimal_lineup.csv`

### Optional Flags

- `--no-sleeper`: Skip Sleeper API and use DraftKings `AvgPointsPerGame` (or `--projections`).
- `--projections <file.csv>`: Use a custom projections CSV (`Name` or `ID`, `Projection`, optional `StdDev`/`Ceiling`/`Floor`).
- `--vegas <file.csv>`: Use a custom Vegas lines CSV instead of The Odds API (`Away,Home,Total,HomeSpread` or `Team,Total,Spread`).
- `--season 2026 --week 15`: Override auto-detected NFL season/week for Sleeper projections.
- `--bring-back`: Require an opposing skill player in the same game as your QB.
- `--no-stack`: Disable requiring a `WR`/`TE` from the same team as your QB (also `--no-qb-stack`).
- `--stack-qb 2`: Double-stack your QB with 2 pass catchers (`WR`/`TE`).
- `--ceiling-weight 0.40`: Lean harder into high-upside/ceiling players (`0.0` = pure mean, `1.0` = pure ceiling; default `0.30`).
- `--lock "Josh Allen" "Ja'Marr Chase"`: Force specific players into every lineup.
- `--exclude "Player Name"`: Exclude specific players.
- `--include-out`: Include players marked `IR`/`OUT`/`SUSP` in `DKSalaries.csv`.
- `--allow-dk-fallback`: Keep players missing from Sleeper/`--projections` using DraftKings `AvgPointsPerGame` (skipped by default so inactive/0-projection players aren't inflated).
- `--league-size 10`: Number of teams in your contest (default `10`).
