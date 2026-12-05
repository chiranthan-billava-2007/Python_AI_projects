# Autonomous Driving – Part 2: Tesla Autopilot and Road Safety

Analysis of the supplied Tesla crash-report file. Part 1 (vehicle object detection) is **not** done in this folder yet.

## Files
- `Tesla_Autopilot_Road_Safety_Analysis.ipynb` – executed notebook (cleaning, EDA, death-event analysis, model and verified-death checks, Spearman and chi-square tests).
- `1740465014_capstone1problemstatement.pdf`, `Dataset.zip`, screenshots – original supplied files (unchanged).
- `data/part2/Tesla - Deaths.csv` – extracted from `Dataset.zip`.
- `data/part1/` – `labels.csv` and `Images.zip` extracted for Part 1 (not used yet).
- `figures/` – saved plots.

## Cleaning summary
- 307 rows read; 5 fully empty rows removed → 302 events.
- Dropped unnamed spacer columns, `Source`, `Note`, and sparse `Deceased 2–4`.
- `-` treated as zero for count columns.
- 8 unparseable years set to missing; implausible counts (for example 92, 261, 353, and year-like values) set to missing rather than counted.

## Key results (302 events)
- 71% of events in the USA; top states CA (91), FL (32). Most events are in 2019–2022.
- 356 deaths in total; most events have one death.
- Tesla driver died in 119 events (39.4%); Tesla occupant(s) died in 47 (15.6%, 95% CI 11.9–20.1%).
- Cyclist/pedestrian involved in 48 events; Tesla hit another vehicle in 112.
- 19 events have a verified Autopilot death count > 0 (57 verified deaths in total).
- Spearman trend of yearly counts (2013+): rho = 0.57, p = 0.066 (not significant at 0.05).
- USA vs other × Tesla-driver death: chi-square p = 0.33 (no evidence of association).

## Limitations
- No mileage or Autopilot-engagement denominator, so no crash rates and no safety comparison.
- News/complaint-based reporting; strong reporting and media bias.
- Several data-entry errors; `Autopilot claimed` is ambiguous and not used as an engagement flag.
- Correlation is not causation.

## Run
```bash
source ~/.venvs/simplilearn/bin/activate
jupyter nbconvert --to notebook --execute --inplace Tesla_Autopilot_Road_Safety_Analysis.ipynb
```
