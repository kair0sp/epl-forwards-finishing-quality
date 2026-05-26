# EPL Forwards Finishing Quality

Interactive scatter plots analysing finishing efficiency among Premier League forwards, separating shot quality from finishing ability.

## Charts

**2023/24 – 2025/26** — `epl_finishing_quality_23-26.py`
This analysis covers the three most recent completed seasons with higher sample thresholds to reduce noise.

## Methodology

### Data
All data is sourced from [Understat](https://understat.com) via the `understat` Python library. Only non-penalty shots taken from inside 18 yards of goal are included. The 18-yard filter removes speculative long-range efforts that distort shot quality averages and are less relevant to finishing ability.

Shot distance is calculated from Understat's normalised X/Y coordinates using the formula:

```
distance = sqrt(((x - 1.0) * 115)² + ((y - 0.5) * 74)²)
```

### Axes
- **X axis** — npxG per shot: the average expected goal value of each shot, reflecting a player's shot quality and positioning
- **Y axis** — finishing differential per shot (goals/shot − npxG/shot): measures how many goals per shot a player scores above or below what their non-penalty shot quality predicted

### Visual encodings
- **Colour** — shots per 90 (red = high volume, blue = low volume)
- **Size** — total non-penalty goals (bigger = more goals scored)

### Bayesian shrinkage
The Y axis applies empirical Bayes shrinkage with a prior strength of 50. This pulls each player's finishing differential towards the league mean, weighted by sample size. Players with fewer shots are pulled more strongly. This prevents small-sample players from appearing deceptively clinical or wasteful.

```
shrunk = (finishing_diff * shots + prior_mean * 50) / (shots + 50)
```

### Filters
- Minimum 90 box shots across the period
- Minimum 2,700 minutes played
- Appeared in at least 2 of the 3 seasons
- Penalties excluded from all metrics

### Manual exclusions
Players who no longer play in the Premier League are excluded even if they meet statistical thresholds, as the charts are intended to reflect the current EPL landscape. Positional exclusions are applied to players classified as forwards by Understat but who primarily operate as midfielders.

## Key findings (2023/24 – 2025/26)

- The league mean finishing differential sits at **−0.030 per shot**, indicating EPL forwards as a group have consistently underperformed npxG inside 18 yards across this period.
- **Matheus Cunha** leads with a shrunk finishing differential of **+0.042** — the only player clearly above zero — converting well above expectation on below-average shot quality across 102 shots.
- **Erling Haaland** scores the most goals (54) and takes high quality chances (npxG/shot: 0.234) but sits at **−0.043** on finishing differential across 286 shots, indicating persistent underperformance relative to his chance quality. Contextually, his goal output is sustained not by clinical finishing but by an elite ability to generate high-value chances through movement and positioning.
- **Dominic Calvert-Lewin** is the worst finisher in the dataset at **−0.086**, underperforming across 159 shots including a 47.9% header rate, the highest of any player analysed.
- **Alejandro Garnacho** is the third worst finisher in the dataset at **−0.057** across 103 shots. This is a meaningful sample for a young player, suggesting a persistent tendency to underconvert rather than a small-sample anomaly. Contextually, this aligns with his playing style as a winger who frequently cuts inside onto his stronger foot from wide positions, often shooting from tough angles under pressure where conversion rates are lower. This is consistent with the broader pattern visible in the chart where wingers as a group cluster mostly towards the left of the X axis, reflecting the lower average shot quality that comes with the cut-inside shot profile.
- **Mohamed Salah** sits below the mean at **−0.035** despite a header rate of just 6.1%, meaning shot type cannot account for his underperformance. Contextually, similar to Haaland, his prolific goal output appears driven by elite decision-making and positioning rather than clinical finishing. Despite consistently occupying high-value positions, he converts them at a below-expectation rate.
- A moderate negative correlation (r = −0.25) exists between header shot percentage and finishing differential, suggesting that headers are inherently harder to convert than foot shots from equivalent positions. Players with high header percentages also tend to have lower npxG per shot, further reflecting the lower expected value assigned to headed chances.

## How to run

```bash
pip install aiohttp understat pandas plotly kaleido
```

Run either script directly. On first run it fetches data from Understat and saves a cache CSV. Subsequent runs load from cache. To refresh data, delete the cache file and re-run.

Outputs are saved to the same directory as the script:
- `.html` — interactive chart (hover tooltips, zoom)
- `.png` — static image for sharing
- `.csv` — cached data (excluded from version control)