# Hourly Wage Prediction & Fairness Audit

This project uses Statistics Canada Labour Force Survey (LFS) data to predict hourly wages. It features a CatBoost predictive model and an analysis of how fairly the model performs across different demographic groups.

## Live API Demo
The model is hosted as a FastAPI service on Render.

Swagger UI (Interactive Docs): https://hrly-wage-prediction.onrender.com/docs

Note: Because I am using a free hosting tier, the first request may take 30-60 seconds to "wake up" the server.

## Data

- **Source:** Statistics Canada, Labour Force Survey Public Use Microdata File (PUMF), monthly files from 2022 onward. The files are not included in this repository; download them from Statistics Canada (https://www150.statcan.gc.ca/n1/en/catalogue/71M0001X ) and place them in `data/`.

- **Split by time:** the model learns from earlier months, is tuned on a later period, and is tested on the most recent months (June–August 2026). This matches how the model is used: it learns from the past and predicts for people today.

## Methodology

1. Data Processing

Target Group: Filtered the data to focus only on employees, as they are the only group with hourly wage information available.

Target: Wages are modelled on a log scale rather than dollars, because a few very high wages would otherwise dominate. No outliers were removed.

Categorical Data: Used CatBoost’s built-in tools to handle categorical variables like Occupation and Province without needing extra encoding steps.

2. Feature Selection & Model Results

Feature Optimization: I used SHAP (Shapley Additive Explanations) to identify which variables had the strongest impact on wages.

API Design: To keep the API user-friendly, I only included the 10 most important features. This prevents users from having to input an excessive amount of information to get a prediction.

Accuracy: The final model achieved a Mean Absolute errors (MAE) of $5.3.

## Results

Tested on the most recent months (June–August 2026), all employees:

| Measure | Value |
| --- | --- |
| Typical error (median) | $4.54/h |
| Average error (mean) | $7.87/h |

For a typical worker, the prediction is off by about $4.50/h. The average error is higher because the model can be very wrong for a small number of high earners. The model plays it safe: it predicts wages that are too high for low earners and too low for high earners.

The model is about 7% too low on the validation months and about 9% too low on the test months. Wages have gone up since the training period, and the model still predicts the older wage levels. The model needs to be retrained regularly.

An earlier version reported an average error of $5.30/h, but that figure benefited from outlier removal and data leakage. The current results correct both.


## Fairness Audit

I performed a fairness check to see if the model's accuracy changes for different groups of people.

Tool: Used the Fairlearn library for the analysis.

How to read the results: errors are shown as a percentage of the person's wage. An error of 20% means the prediction is usually off by about a fifth of the actual wage; for someone earning $25/h, that's about $5 too high or too low.

Findings:

- **Age:** the biggest difference. Predictions are off by about 12% for workers aged 15–19, whose wages are mostly close to the minimum wage, and by about 25% for workers 70 and over, whose wages vary much more.
- **Gender and education:** the model is less accurate for men than for women at every education level, and less accurate the more education people have: off by about 14% for women with some high school, and about 26% for men with a degree above a bachelor's. It guesses too low by about the same amount for all of these groups.
- **Immigration:** the model is about equally accurate for everyone (off by 19–22%), but it guesses non-immigrants' wages about 10% too low and recent immigrants' wages only about 4% too low. Compared with everyone else, recent immigrants get predictions that are too generous. The model doesn't know who is a recent immigrant, so it can't account for the fact that recent immigrants often earn less than people with the same job and education.
- **Province:** about equally accurate everywhere (off by about 19–21%). Predictions are more too low in the Atlantic provinces (about 11%) than in Alberta (about 7%).

Note: This is an analytical audit; the API provides the raw prediction based on the trained model.

## Limitations

- The model predicts the wage levels of its training period, so its predictions fall further behind as wages rise.
- Errors in dollars are larger for high earners, and the model rarely predicts more than about $120/h.
- The model uses gender as an input, so its predictions reflect the gender pay gap in the data. That's appropriate for describing wages, but the model shouldn't be used to set or judge individual pay.


## Next steps

- Add conformal prediction intervals, so the API returns a range that contains the true wage 90% of the time, and check that this holds for every group in the fairness audit.
- Adjust for wage growth so predictions stay current, and track model tuning experiments with MLflow.
