# Flu Shot Learning: Predicting H1N1 and Seasonal Flu Vaccine Uptake

A multilabel classification project that predicts whether survey respondents received the **H1N1** and **seasonal flu** vaccines, using Random Forest models, CRISP-DM and hyperparameter tuning with GridSearchCV.

> **Context:** individual assignment from the Higher Diploma in Science in Data Analytics (NFQ Level 8) at City College Dublin (Applied Machine Learning module). This is academic work, not a production model.

## Data

Based on the U.S. National 2009 H1N1 Flu Survey (DrivenData "Flu Shot Learning" competition). The data is not redistributed here; see [`data/README.md`](data/README.md) for how to download it.

## Approach (CRISP-DM)

1. **Business understanding:** predict two binary outcomes (H1N1 and seasonal vaccine) to support targeted public-health campaigns.
2. **Data understanding:** 10 visualisations (5 univariate, 5 against vaccination outcome).
3. **Data preparation:** median imputation for numeric variables, mode imputation for categorical variables, label encoding, 60/20/20 stratified train/validation/test split. No scaling, since Random Forest does not need it.
4. **Modelling:** a baseline Random Forest (default settings) and a tuned model (GridSearchCV, 5-fold stratified cross-validation, optimising F1) for each target.
5. **Evaluation:** ROC-AUC, F1, precision and recall on the validation set.

## Results (validation set)

| Target | Model | ROC-AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|
| H1N1 | Baseline | 0.822 | 0.514 | 0.683 | 0.412 |
| H1N1 | Tuned | 0.829 | 0.505 | 0.676 | 0.403 |
| Seasonal | Baseline | 0.849 | 0.760 | 0.765 | 0.756 |
| Seasonal | Tuned | 0.855 | 0.766 | 0.773 | 0.760 |

**What this shows**
- The seasonal-vaccine model performs consistently better than the H1N1 model.
- Tuning gave only small gains (ROC-AUC up by about 0.006 to 0.007 on both targets). For H1N1, F1 and recall were slightly **lower** after tuning.
- H1N1 recall is low (about 0.40): the model misses many vaccinated respondents. The class imbalance and the limited signal in the features are the likely causes. Better feature engineering or class-imbalance handling would be the next step, and I have not tested them.

## Selected exploratory findings

People whose doctor recommended the H1N1 vaccine were much more likely to be vaccinated, and uptake varied clearly by age group.

![Doctor recommendation vs H1N1 vaccination](images/doctor_recommendation_vs_h1n1.png)
![Age group vs H1N1 vaccination](images/age_group_vs_h1n1.png)

## Run it

```bash
pip install pandas numpy seaborn matplotlib scikit-learn jupyter
jupyter notebook flu_shot_learning.ipynb
```

The notebook uses a fixed random seed (`RANDOM_STATE`) so the splits and results are reproducible.

## Tools

Python, Pandas, NumPy, Seaborn, Matplotlib, scikit-learn (RandomForestClassifier, GridSearchCV, StratifiedKFold).
