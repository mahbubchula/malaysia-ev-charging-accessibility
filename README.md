# Public EV charging accessibility in the Klang Valley, Malaysia

Code, processed data and figures for the study *Where can high-rise residents charge? Mapping public electric vehicle charging accessibility and equity in the Klang Valley, Malaysia*.

The analysis measures road-network accessibility to public AC and DC chargers with a Gaussian two-step floating catchment area model on an H3 hexagon grid. It calibrates a cell-level high-rise housing measure to the 2020 census, identifies home charging deserts, tests their robustness, and explains accessibility with eight models (compared against a mean baseline) under spatial block cross-validation and held-out SHAP.

## Contents

| Folder | Contents |
|---|---|
| `code/` | Analysis scripts, run in the order below |
| `data/processed/` | Processed datasets and result tables |
| `figures/` | Figures 1 to 12 as PDF and 600 dpi PNG, with captions |

## Reproducing the results

```bash
conda create -n evcharge python=3.11
conda activate evcharge
pip install -r requirements.txt

python code/01_chargers.py       # charger register: MEVnet and Open Charge Map, cleaned and merged
python code/02_grid.py           # H3 grid with WorldPop population rescaled to DOSM
python code/03_network.py        # OpenStreetMap road network and cell to charger distances
python code/04_accessibility.py  # G2SFCA accessibility and scenarios
python code/05_highrise.py       # high-rise share calibrated to the 2020 census
python code/06_deserts.py        # home charging deserts
python code/07_robustness.py     # sensitivity and Monte Carlo tests
python code/09_models.py         # model benchmark with spatial block cross-validation
python code/10_shap.py           # held-out SHAP analysis
python code/08_figures.py        # all figures, from saved results only
```

`fstudio.py`, `plots.py` and `plots_extra.py` are plotting helpers used by `08_figures.py`. Each script lists its inputs and outputs in its header. Because `data/processed/` is included, any stage can be rerun on its own, and `08_figures.py` redraws every figure without re-estimating anything.

## Raw data

Raw downloads are not redistributed. They are free to obtain from the original providers. Place them under `data/raw/` as follows:

| Folder | Source |
|---|---|
| `data/raw/mevnet/` | PLANMalaysia MEVnet charger register (public feature service), retrieved 26 November 2026 |
| `data/raw/ocm/` | Open Charge Map, Malaysia, with reference data, retrieved 26 November 2026 |
| `data/raw/boundaries/` | DOSM state and district boundaries |
| `data/raw/dosm/` | DOSM district population, household income (HIES) and 2020 census housing reports |
| `data/raw/worldpop/` | WorldPop 2020 constrained 100 m population counts, Malaysia |
| `data/raw/ghsl/` | GHSL R2023A built height (2018) and built volume (2020) tiles, R9_C29 |
| `data/raw/jpj/` | JPJ vehicle registrations from data.gov.my |

The road network is the OpenStreetMap extract of 24 November 2026. OpenStreetMap data are © OpenStreetMap contributors, available under the Open Database Licence.

## Contact

Questions about the data or code can be sent to the corresponding authors of the article.
