# Predicting Perishable Grocery Stockouts
## An Early-Warning System for Proactive Inventory Replenishment

**Course:** DATA602 : Principles of Data Science  
**University:** University of Maryland  
**Group Members:** Kalash Singh, Diksha Pal, and Durga Sreelaasya Vemula

## Project Overview

Stockouts occur when a product becomes unavailable. For perishable groceries, insufficient inventory can lead to lost sales, while excessive replenishment can increase spoilage.

Our project investigates whether machine learning can predict which store–product combinations will experience a stockout **between noon and before 6 PM**. We also rank products by risk within each store and day to help prioritize inventory checks.

The current implementation predicts stockout occurrence and ranks risk. Stockout-duration prediction remains future work.

## Research Questions

- How are morning sales and recent stockout history associated with later stockouts?
- Does Gradient Boosting improve prediction compared with Logistic Regression and a simple historical benchmark?
- How many stockout cases can be identified by checking only the highest-risk products?

## Dataset

We use [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K), a public dataset containing hourly fresh-food sales and stockout annotations.

| Characteristic | Coverage |
| --- | --- |
| Original training records | 4,500,000 |
| Original evaluation records | 350,000 |
| Store–product time series | 50,000 |
| Stores | 898 |
| Cities | 18 |
| Training period | March 28–June 25, 2024 |
| Evaluation period | June 26–July 2, 2024 |
| Original columns | 19 |

Each row represents one store–product–day and contains 24 hourly sales entries and 24 stock-status entries. Additional variables include discounts, holidays, promotional activity, and weather.

Stock-status annotations allow us to distinguish unavailable products from products with no sales.

## Repository Contents

| File | Description |
| --- | --- |
| [602_Checkpoint_3_final.ipynb](602_Checkpoint_3_final.ipynb) | Complete project notebook with preprocessing, EDA, modeling, evaluation, and visualizations |
| [index.html](index.html) | HTML export of the notebook for browser viewing and GitHub Pages |
| README.md | Project overview, results, and instructions |

## Data Cleaning and Preparation

We performed the following checks and transformations:

- Converted dates to datetime format.
- Checked missing values and duplicate store–product–date records.
- Verified that hourly arrays contain 24 entries.
- Checked for missing, infinite, and negative hourly sales.
- Confirmed that stock-status values contain only 0 and 1.
- Compared calculated hourly stockout totals with the supplied daily counts.
- Treated zero discounts as missing and filled them using store–product medians, product medians, and a full-price fallback.
- Capped discounts above one at one.
- Retained potential sales outliers because unusually high sales may represent legitimate demand.

We created historical features using previous-day observations and seven-day rolling summaries. Historical calculations exclude the current day.

## Exploratory Data Analysis

Our exploration included:

- Frequency analysis of afternoon stockouts.
- Morning-sales summary statistics, histograms, boxplots, and IQR-based outlier detection.
- Spearman correlation analysis.
- Promotional versus non-promotional stockout-rate comparisons using paired statistical tests and bootstrap confidence intervals.
- Hourly stockout patterns.
- Morning demand relative to historical sales.

### Main Findings

- Under the broader exploratory definition of noon to before 10 PM, afternoon stockouts occurred in **43.33%** of original training records.
- Before-6-PM stockout risk increased from approximately **9% to 41%** across increasing morning-sales-ratio groups.
- Among eligible training records with history, stockout risk was **33.7%** following a previous-afternoon stockout, compared with **15.2%** otherwise.
- Promotional days had an average paired afternoon stockout rate **5.85 percentage points higher** than non-promotional days. This is an association and does not establish causation.

The broader EDA target differs from the final modeling target, which focuses on eligible products and stockouts before 6 PM.

## Modeling Approach

This is a **supervised binary classification problem using historical time-series features**.

A record is eligible when the hourly stock status immediately preceding noon indicates availability. The target equals:

- **1:** Any stockout occurs during hours 12 through 17.
- **0:** No stockout occurs during that window.

The hourly eligibility rule approximates availability at noon.

### Features

Both fitted models use the same 16 input columns:

- Morning sales and morning stockout status.
- Discount.
- Precipitation, temperature, humidity, and wind level.
- Holiday and activity flags.
- Day of week.
- Previous-day stockout indicators.
- Seven-day stockout rate.
- Previous-seven-day average morning and afternoon sales.
- Morning sales relative to the historical morning average.

### Models Compared

**Naive benchmark**

Predicts a stockout today if one occurred yesterday afternoon.

**Logistic Regression**

Provides a fast, interpretable baseline. Its preprocessing includes log-transformed sales, numeric scaling, missing-value imputation, and weekday encoding. We use balanced class weights and a decision threshold of 0.50.

**Histogram-based Gradient Boosting**

Uses scikit-learn’s `HistGradientBoostingClassifier` to capture nonlinear relationships and feature interactions.

We tested:

- Learning rates: 0.05 and 0.10.
- Maximum leaves: 31 and 63.
- Boosting iterations: 200.
- Early stopping: disabled.
- Class weights: balanced.

The selected configuration uses a learning rate of **0.05**, **63 maximum leaves**, and a decision threshold of **0.45**.

## Training and Evaluation

We split the data chronologically to represent predicting later outcomes using historical information.

| Stage | Dates | Eligible records |
| --- | --- | ---: |
| Earlier training for Gradient Boosting tuning | April 4–June 18, 2024 | 3,333,981 |
| Validation for settings and threshold selection | June 19–25, 2024 | 311,740 |
| Later evaluation | June 26–July 2, 2024 | 310,526 |

After selection, Gradient Boosting was retrained on all **3,645,721 eligible training records** through June 25. Logistic Regression also uses the full eligible training period.

Evaluation history updates daily using completed earlier days, representing a rolling daily prediction process.

## Results

The following values are the notebook’s reported evaluation results.

| Approach | Precision | Recall | F1 | Average Precision | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive benchmark | 0.303 | 0.537 | 0.387 | 0.257 | 0.610 |
| Logistic Regression, threshold 0.50 | 0.377 | 0.635 | 0.473 | 0.414 | 0.748 |
| Gradient Boosting, threshold 0.50 | 0.379 | 0.666 | 0.483 | 0.441 | 0.760 |
| Gradient Boosting, threshold 0.45 | 0.352 | 0.734 | 0.476 | 0.441 | 0.760 |

Gradient Boosting provides stronger overall ranking in this evaluation.

At threshold 0.45, it detects **6,309 additional stockout cases** compared with Logistic Regression at 0.50, while producing **19,020 additional false alarms**.

We select this operating point to emphasize detection. Its practical suitability depends on checking capacity and operational costs, which were not measured.

### Risk Ranking

We rank eligible products separately within each store and day.

| Targeted highest-risk group | Actual records selected | Precision | Share of all stockouts captured |
| --- | ---: | ---: | ---: |
| Top 10% | 9.09% | 49.18% | 21.89% |
| Top 20% | 19.18% | 43.12% | 40.52% |

Actual selection shares differ from the nominal percentages because of group sizes and tied percentile ranks.

Risk scores support prioritization but have not been established as calibrated probabilities.

## Visualizations

The notebook includes:

- Stockout-frequency charts.
- Morning-sales distributions and boxplots.
- Spearman correlation heatmaps.
- Promotional-rate comparisons.
- Hourly stockout patterns.
- Model and threshold comparisons.
- Confusion matrices.
- Daily actual stockout and predicted warning rates.
- Precision–recall curves.
- Risk-ranking performance charts.
- Example predictions compared with actual outcomes.

## Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/kalsin98/DATA602_Predicting_Perishable_Grocery_Stockouts.git
cd DATA602_Predicting_Perishable_Grocery_Stockouts
```

### 2. Install dependencies

```bash
python -m pip install jupyterlab datasets pandas numpy matplotlib seaborn scipy scikit-learn
```

Use a recent scikit-learn version that supports `class_weight` in `HistGradientBoostingClassifier`.

### 3. Open the notebook

```bash
jupyter lab
```

Open `602_Checkpoint_3_final.ipynb` and run the cells in order. Alternatively, open the notebook in Google Colab.

The dataset downloads from Hugging Face. Processing millions of records and training multiple models requires sufficient memory and can take considerable time.

Use a standard Python notebook runtime rather than browser-only JupyterLite. Package versions are not pinned, so exact reproducibility across environments is not guaranteed.

### 4. Export to HTML

To export the notebook with its saved outputs:

```bash
jupyter nbconvert --to html 602_Checkpoint_3_final.ipynb --output index.html
```

The HTML version displays saved results. It does not execute the models in the browser.

## Limitations

- Evaluation covers one week and does not establish performance across seasons, retailers, or entirely new stores and products.
- Realized daily weather may include information unavailable at noon. These inputs should be replaced with forecasts available at the cutoff or historical weather.
- Discount-imputation statistics were calculated before the internal validation split. Strict validation requires fitting these statistics on the earlier training portion.
- Observed sales can underestimate demand during stockouts.
- Stockout-duration prediction is not implemented.
- No prospective study demonstrated prevented stockouts, reduced waste, or financial savings.

## Ethics and Responsible Use

The dataset represents one retailer and may not generalize to other retail settings. Historical stockouts can reflect operational constraints that a model may reproduce.

We document cleaning assumptions, model settings, evaluation methods, and limitations. The analyzed fields contain no direct customer identifiers, and we made no attempt to identify individuals.

We have not completed a formal fairness audit. Future evaluation should compare performance across stores, cities, and product categories.

Predictions should support staff judgment. Replenishment decisions should also consider current inventory, shelf life, delivery constraints, and potential waste.

## Future Work

- Ensure every input is available at the prediction cutoff.
- Fit preprocessing strictly within each training period.
- Evaluate across longer periods and store/product subgroups.
- Calibrate risk scores.
- Predict stockout duration.
- Choose thresholds using replenishment capacity and measured costs.
- Test operational impact through a prospective pilot.

## Team Contributions

| Member | Main contributions |
| --- | --- |
| Diksha Pal | Noon and historical features, chronological data preparation, Logistic Regression, and naive benchmark |
| Kalash Singh | data cleaning and preprocessing, Gradient Boosting, hyperparameter and threshold tuning, model comparison, and risk ranking |
| Durga Sreelaasya Vemula | EDA and validation support, results visualizations, prediction examples, risk-ranking visualization, interpretation, and conclusions |

Data cleaning, exploratory analysis, and final review involved shared team effort.

## References

- [FreshRetailNet-50K dataset](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)
- Wang, Y., Gu, J., Long, L., Li, X., Shen, L., Fu, Z., Zhou, X., and Jiang, X. (2025). *FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset for Latent Demand Recovery and Forecasting in Fresh Retail*. [arXiv:2505.16319](https://arxiv.org/abs/2505.16319)
