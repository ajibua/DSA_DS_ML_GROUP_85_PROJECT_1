# Classifying Climate-Sensitive Death Records

**Digital SkillUp Africa DS/ML Capstone Project 2026**
Author: Ajibua David Oluwadamilare

Binary classification: predict whether a record is **climate-sensitive** (is_climate_sensitive: 1 = yes, 0 = no) from demographic, location, date and same-day weather information.

## Highlights

- **Final model:** tuned Extra Trees, mean location-held-out **ROC-AUC 0.8235 ± 0.0064** (pooled out-of-fold PR-AUC 0.888, accuracy 0.748, F1 0.809), against 0.500 ROC-AUC and 0.651 accuracy for the majority-class baseline.
- **Realistic validation:** only 1 of the 11 test locations appears in the training data, so every model is validated with 5-fold cross-validation **grouped by location**, and raw coordinates are excluded from the features.
- **What drives predictions:** year of death and age. Same-day weather adds almost nothing.
- **Test predictions:** 1,030 test records scored, 67.5% predicted positive (training rate 65.1%).

## Data

| Item | Description |
|---|---|
| Train.csv | 3,146 labelled records, 13 columns (39 locations) |
| Test.csv | 1,030 unlabelled records (11 locations) |
| Predictors | zone (Rural / Peri_urban), gender, date of death, age, average / maximum / minimum temperature, precipitation, latitude, longitude, location |
| Target | is_climate_sensitive, 65.1% positive |

The data files are not redistributed here. Place Train.csv and Test.csv in the same folder as the notebook.

## Approach

1. **Exploratory analysis:** target balance, missing values, age, gender and zone effects, label share by year, weather distributions.
2. **Train-test comparison:** location overlap, age, weather and zone mix, latitude range.
3. **Location-grouped validation:** StratifiedGroupKFold with an assertion that no location appears in both train and validation within any fold.
4. **Feature engineering:** age bands, seasonality, weather and interaction features, producing the final CORE_FEATURES set.
5. **Model comparison:** majority-class baseline, logistic regression, Random Forest, Extra Trees, Gradient Boosting and a soft-voting ensemble, plus ablations for raw coordinates and year.
6. **Tuning:** randomised search on ROC-AUC with location-grouped folds, checked with **nested cross-validation**.
7. **Threshold analysis:** sweep of decision thresholds; 0.50 is used as the final cutoff.
8. **Interpretation and error analysis:** permutation importance and accuracy by age group, zone, gender and location.
9. **Final predictions:** refit on all 3,146 training records and score the test set.

## Results (5-fold location-grouped CV, pooled out-of-fold, threshold 0.50)

| Model | ROC-AUC | PR-AUC | F1 | Accuracy |
|---|---|---|---|---|
| Majority-class baseline | 0.5000 | 0.6507 | 0.7884 | 0.6507 |
| Logistic regression (untuned) | 0.8073 | 0.8806 | 0.8114 | 0.7451 |
| Tuned Random Forest | 0.8167 | 0.8862 | 0.8034 | 0.7378 |
| Tuned Gradient Boosting | 0.8180 | 0.8872 | 0.8103 | 0.7435 |
| Soft-voting ensemble (4 models) | 0.8195 | 0.8864 | 0.8131 | 0.7483 |
| **Tuned Extra Trees (final)** | **0.8211** | **0.8880** | **0.8089** | **0.7483** |

Nested cross-validation (hyperparameters re-tuned inside each outer fold) gives the same mean outer-fold ROC-AUC of 0.8235 ± 0.0064, so the result is not an artefact of tuning on the validation locations.

## Key findings

- Label rates differ strongly by age: 92.3% positive for ages 1-4, 78.8% for infants, 51.0% for ages 15-49 and 32.4% for ages 50+. death_year is the single most important feature, followed by age-related features.
- In practice the model works largely as an **age-band classifier**: at the 0.50 threshold it labels all children aged 1-14 positive and almost everyone aged 50+ negative. For ages 15-49 accuracy is only 58.1%, close to a coin flip.
- Same-day temperature and precipitation overlap heavily between classes and add almost no predictive value.

## Repository contents

```
.
├── DSA_Capstone_project_1_final.ipynb   # full analysis and modelling notebook
├── requirements.txt
├── submission.csv                        # test predictions: ID and label
├── test_predictions.csv                  # ID, label and predicted probability
└── README.md
```

## How to run

```bash
git clone https://github.com/ajibua/DSA_DS_ML_GROUP_85_PROJECT_1.git
cd DSA_DS_ML_GROUP_85_PROJECT_1
pip install -r requirements.txt
jupyter notebook DSA_DS_ML_GROUP_85_PROJECT_1.ipynb
```

Put `Train.csv` and `Test.csv` in the same folder and run all cells from top to bottom. The notebook writes test_predictions.csv and submission.csv.

## Limitations

- **The year effect needs caution.** The label share falls from about 77-80% in 2008-2010 to about 46-54% in 2018-2021, and 2007 has a single record. This may reflect changes in how records were collected or labelled rather than climate sensitivity. The model should not be extrapolated beyond 2022.
- **Weak signal for adults.** Accuracy for ages 15-49 is 58.1%, and accuracy by location ranges from 0.634 to 0.882.
- **Optimism in model and threshold choice.** The threshold and final model were chosen on the same out-of-fold predictions they are scored on, so the reported F1 and accuracy are slightly optimistic.
- **Association, not causation.** The results describe patterns in recorded labels and do not establish individual-level causes.

## Next steps

- Add lagged climate-exposure features (7/30/90-day rainfall, hot days, vegetation, terrain) and test them with the same location-grouped validation.
- Choose the threshold by use case: 0.50 for overall accuracy, or about 0.42 when recall matters more.
- Clarify the year trend with the data owners before using the model outside 2007-2022.