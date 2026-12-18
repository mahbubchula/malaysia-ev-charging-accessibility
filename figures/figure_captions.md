# Figure captions

All figures are produced by `code/08_figures.py` from the saved results in `data/processed/`.
Each figure is provided as PDF and as PNG at 600 dpi, 180 mm wide, numbered in order of presentation.
Hexagons are H3 resolution 8 cells (about 0.86 km² each). Grey cells have no residents.

**Fig. 1. Study area.**
(a) Population density per hexagon, from WorldPop 2020 scaled to the 2026 district estimates, with expressways.
(b) Public charger sites: existing sites from MEVnet and Open Charge Map (806 sites), with symbol area proportional to the number of chargers, and the 1,759 sites where MEVnet lists proposed chargers.
(c) Existing chargers in MEVnet by type of host site.
(d) Existing chargers by district; labels give chargers per 10,000 residents.
(e) Electric cars registered in Malaysia per year; labels give the share of all new car registrations. The 2026 bar covers January to October.

**Fig. 2. Research framework.**
Five stages: data, processing, scenarios, analysis, and sensitivity analysis with policy outputs. The miniature maps and charts inside the nodes are drawn from the study data.

**Fig. 3. High-rise housing measure.**
(a) Estimated share of residents in high-rise housing per hexagon.
(b) District shares from building data against the 2020 census: one height threshold for all districts (open circles) and district-specific thresholds (filled circles).
(c) District share as a function of the height threshold; dots mark the census share at the threshold chosen for each district.
(d) Residents of each district by the high-rise share of their cell, in the classes of panel (a).

**Fig. 4. Accessibility to public charging.**
Chargers per 10,000 residents under the current network, from the Gaussian two-step floating catchment area model with road-network distance.
(a) AC chargers, 5 km catchment. (b) DC chargers, 10 km catchment. Blue cells have no charger within the catchment.
(c) and (d) Share of each district's residents in the classes of panels (a) and (b); labels give the share with no charger in reach.

**Fig. 5. Equity of access.**
(a) Lorenz curves with Gini coefficients in brackets; the shaded area and the annotation refer to the current AC network.
(b) Mean AC accessibility by district, current and with planned chargers, with the ratio between them.
(c) Mean AC accessibility of landed and high-rise residents by scenario.
(d) Share of residents with no AC charger within 5 km by road, current and with planned chargers.

**Fig. 6. Home charging desert zones.**
(a) Current network. (b) With planned chargers.
High-rise cells have at least 50% of residents in high-rise housing. Low access is below 1.29 AC chargers per 10,000 residents, the level of the median resident under the current network, in both panels.
Black outlines mark significant clusters of high high-rise share and low neighbouring accessibility (bivariate local Moran's I on log accessibility, 999 permutations, pseudo p < 0.05).
(c) Residents by zone under the three scenarios and the flows between them; ribbon colour follows the zone of origin.

**Fig. 7. High-rise residents with low public AC access.**
(a) Number by district and scenario.
(b) Share of each district's high-rise residents, current against planned. Klang, Gombak and Kuala Lumpur are highlighted.

**Fig. 8. Model benchmark.**
(a) Held-out R² under 250 km² spatial blocks with 95% block-bootstrap intervals, for default settings and nested tuning.
(b) Held-out R² with default settings under three validation schemes; labels give the ratio of the random-fold score to the 250 km² block score.
(c) Observed against held-out predictions of LightGBM; desert cells in red.
(d) Held-out residuals.

**Fig. 9. Held-out SHAP values of LightGBM.**
(a) Distribution of SHAP values by feature; colour gives the feature value.
(b) Share of total importance: LightGBM with 95% block-bootstrap intervals, the other tree ensembles, and permutation importance.
(c) Importance rank of the seven leading features in each spatial fold.

**Fig. 10. Effects of the six leading features.**
Held-out SHAP values (points, desert cells in red) and accumulated local effects of the final model with 95% bootstrap bands (black lines), on the scale of log(1 + AC accessibility).
Dashed lines mark where the accumulated effect changes sign. The strips at the bottom show the distribution of each feature for desert cells and other cells.

**Fig. 11. What limits access.**
(a) Feature group with the largest negative SHAP contribution in each low-access cell; desert cells are outlined, and the legend gives the share of low-access residents.
(b) Mean SHAP contribution of each feature group by zone.
(c) SHAP interaction values among the eight leading features, as a share of total attribution.
(d) Joint contribution of distance to a mall and the number of offices within 5 km; desert cells are ringed.
(e) Local explanation of a desert cell in Klang.
(f) Local explanation of the largest over-prediction, a cell beside a mall with no charger in reach.
In (e) and (f), dashed lines mark the base value and solid lines the prediction.

**Fig. 12. Sensitivity analysis.**
(a) Residents in desert cells under 15 specifications; brackets give the share of the main desert cells retained; the shaded band spans the range across specifications.
(b) to (d) Simulation of chargers missing from the register under three placement hypotheses, 500 draws per point, with means and 5th to 95th percentile bands: (b) Gini coefficient, (c) share of main desert cells retained, (d) ratio of mean accessibility in Kuala Lumpur to the lowest district.

SHAP values describe how each feature moves the model's prediction. They are not causal effects.
