# Foundation & Advanced ML

A learning curriculum, built project by project by hand, with Claude as guide and roadmap
maker. Each project is a small, tested, production-style pipeline that reuses the same blueprint:

```
src/<package>/   data -> features -> models -> training -> evaluation -> inference -> cli
tests/           one test per promise
notebook/        reproducible analysis
pyproject.toml   installable package + pytest config
README.md        problem, flow, results, learnings
```

The path runs from foundations (decision trees, PCA, association rules / apriori)
to advanced topics (recommender systems and beyond).

## Projects

| # | Project | Topic | Status |
|---|---|---|---|
| 1 | [Recommender system](Recommender%20system/) | Rating prediction, collaborative filtering | notebook ~80%, package ~40% |
| 2 | [Recommender System - Grocery Retail](Recommender%20System%20-%20Grocery%20Retail/) | Recommender, grocery retail | done (HTML export pending) |
| 3 | [Customer Segmentation](Customer%20Segmentation/) | Clustering / segmentation | not started |
| 4 | [Model Diagnostics](Model%20Diagnostics/) | Interpretation, bias-variance (churn) | not started |
| 5 | [Model Tuning and Optimization](Model%20Tuning%20and%20Optimization/) | Hyperparameter tuning (fraud) | not started |
| 6 | [Ensemble Learning](Ensemble%20Learning/) | Ensembles (churn) | not started |

## Templates

- [`templates/recommender_template.py`](templates/recommender_template.py): a reusable recommender pipeline (config -> split in time -> models -> metrics -> tune on validation -> test once -> serve). Only the config cell changes per project.

## Conventions

- `Dump/` holds the reference material (exercise briefs, original datasets) each project is built from. It is **not** committed.
- Data and generated outputs (`data/raw`, `artifacts`, `reports`) are git-ignored in every project.
- Each project has its own README explaining its business problem and flow.

## References

- **Theory and concepts:** *Data Mining for Business Analytics*, Shmueli, Bruce, Gedeck, Patel, Wali.
- **Approach and code patterns:** *Approaching (Almost) Any Machine Learning Problem*, Abhishek Thakur.
- Code written here aims to be production quality and deployment ready. The books are references, not templates, so the code may differ from them.
