# HEA property prediction figures

## Figure 1. Dataset, grouped validation and P³-MTL-FiLM

![Methods schematic](fig01_methods.png)

**a,** The curated dataset comprises 1,135 alloy records. Connected components link records with identical compositions or the same recorded literature source. Each component is assigned to one outer test fold per repeat. Records with unknown sources can still be linked by exact composition. **b,** Element attention and pooling encode composition. A processing embedding conditions the composition representation through feature-wise linear modulation (FiLM). A shared multilayer perceptron (MLP) fuses this representation with composition-derived descriptors and processing features. The ordered strength head guarantees UTS ≥ YS. Phase is a four-label auxiliary output (FCC, BCC, HCP and intermetallic). The weighted loss masks unobserved mechanical targets. The neural training procedure fits input transformations on the inner training partition and uses grouped validation for early stopping.

## Figure 2. Split protocol and yield-strength ablation

![Results](fig02_results.png)

**a,** ExtraTrees with the complete feature set and raw training targets, evaluated under random and grouped cross-validation (CV). **b,c,** Yield-strength (YS) R² and mean absolute error (MAE) on the original MPa scale for neural ablations and ExtraTrees on the frozen grouped test folds. STL is single-task learning and MTL is multi-task learning. Neural results cover YS. UTS (ultimate tensile strength) and EL (elongation) appear in the three-target ExtraTrees comparison. Large markers and whiskers indicate fold mean ± sample standard deviation (25 folds from five repetitions of five-fold CV). Small markers show individual test folds with vertical jitter for readability. The whiskers describe fold variability. These panels show descriptive metrics and contain no hypothesis tests.

The plot uses 1,107 labeled records for YS, 438 for UTS and 492 for EL. The accompanying `fold_source.csv` contains the fold indices, test sample counts and scores used for plotting. ExtraTrees uses composition, descriptors and processing features. Its `(raw)` and `(log1p)` labels refer to the training target transformation.

## Reproduction

Run `uv run --with matplotlib python scripts/plot_paper_figures.py` from the repository root. The script reads the formal experiment outputs when present and otherwise uses the bundled `figures/fold_source.csv`. Figures are available as editable SVG, vector PDF and 300 dpi PNG.
