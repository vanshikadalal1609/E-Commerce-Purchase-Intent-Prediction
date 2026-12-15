# Internship Project Report: E-Commerce Purchase Intent Prediction

## Abstract
This project estimates whether an online shopping session is likely to end in a purchase. It uses session engagement and visitor attributes, compares four supervised classifiers, and provides a Streamlit interface for single-session and batch predictions.

## Objectives
Explore conversion-related browsing signals; build a reproducible preprocessing pipeline; compare classifiers with metrics suited to an imbalanced target; and deliver an interactive application.

## Dataset
The UCI Online Shoppers Purchasing Intention Dataset contains 12,330 sessions, 17 predictors and the binary Revenue target. Inputs cover administrative, informational and product page counts/durations, bounce and exit rates, page value, special-day proximity, month, operating system, browser, region, traffic type, visitor type and weekend.

## Methodology
A stratified 80/20 train-test split uses random state 42. Numeric fields are median-imputed and standardised; categorical fields are most-frequent-imputed and one-hot encoded. Preprocessing is fitted inside a scikit-learn Pipeline. Candidate models are Logistic Regression, Random Forest, Extra Trees and Histogram Gradient Boosting.

## Evaluation
The pipeline reports accuracy, precision, recall, F1, ROC-AUC and PR-AUC. PR-AUC is the primary selection metric with F1 as a tie-breaker. Permutation importance on the held-out test set describes global model reliance. The default classification threshold is 0.50 and should be tuned to business costs.

## Application
The dashboard includes exploratory charts, individual probability estimates, CSV batch scoring, model comparison, a confusion matrix and permutation-importance visualisation.

## Results
Measured metrics are generated during model training and saved under artifacts. No performance results are pre-filled or fabricated.

## Limitations and future work
The dataset reflects historical sessions and may not represent current visitors. Predictions are not causal. Future work includes calibration, threshold optimisation, cross-validation, local explanations, drift checks and privacy review.

## Conclusion
The project demonstrates an end-to-end supervised learning workflow from data acquisition through evaluation and an interactive application.
