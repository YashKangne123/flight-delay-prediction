# Project Presentation Guide & Viva Defense Q&A
## Project: Predictive Modeling for Commercial Flight Delays Using Flight Operations and Meteorological Telemetry
**Student:** Yash Kangane | **Subject:** Practical Machine Learning (PML)

---

## 1. Slide-by-Slide Presentation Structure (8-10 Minute Presentation)

### Slide 1: Title & Introduction
* **Title:** Predictive Modeling for Commercial Flight Delays Using Flight Operations and Meteorological Telemetry.
* **Talking Point:** *"Good morning respected faculty. Today I present my Practical Machine Learning project on predicting commercial flight delays. Flight delays cost airlines billions of dollars every year and cause passenger frustration. Our goal is to predict whether a scheduled commercial flight will be delayed by 15 minutes or more before it departs."*

### Slide 2: Problem Statement & Objectives
* **Definition:** Per FAA guidelines, a flight is delayed if departure delay $\ge 15$ minutes.
* **Key Objectives:**
  1. Fuse flight operational schedules with hourly meteorological telemetry.
  2. Handle real-world data quality issues (duplicates, missing values, sensor outliers).
  3. Compare 3 machine learning algorithms (Logistic Regression, Decision Tree, Random Forest).
  4. Optimize hyperparameters using GridSearchCV and analyze feature importances.

### Slide 3: Dataset Collection & Understanding (Step 2 & 3)
* **Dataset:** 101,850 flight records merged with hourly NOAA weather telemetry.
* **Target Variable:** `is_delayed` (Binary: `0` = On-time [78%], `1` = Delayed [22%]).
* **Key Features:** Scheduled hour, flight distance, carrier, origin airport (JFK, LGA, EWR), temperature, wind speed, visibility, and precipitation.

### Slide 4: Data Cleaning & Preprocessing (Step 5)
* **Duplicates:** Detected and removed **1,845 duplicate records** using `drop_duplicates()`.
* **Outliers:** 
  * Detected impossible distances (e.g., negative distance errors and > 12,000 miles). Cleaned by filtering to domestic range ($50 \le \text{distance} \le 6,000$ miles).
  * Detected faulty wind speed sensor spikes (> 150 mph) and capped them.
* **Missing Values:**
  * Numerical weather features imputed using the **median** (because median is robust against extreme outliers).
  * Categorical aircraft tail numbers imputed with `'Unknown'`.

### Slide 5: Feature Engineering & Selection (Step 6)
* **Why Feature Engineering?** Domain knowledge improves model predictive power.
* **Engineered Features:**
  1. `is_evening`: 1 if flight departs between 16:00 and 21:00 (network delay accumulation).
  2. `is_weekend`: 1 for Saturday/Sunday flights.
  3. `severe_weather_flag`: 1 if visibility < 4 miles, wind speed > 22 mph, or precipitation > 0.05 inches.
* **Encoding:** One-Hot Encoding on `carrier` and `origin`.

### Slide 6: Train-Test Split & Model Selection (Step 7, 8, 9)
* **Train-Test Split:** 80% Training (40,000 samples) and 20% Testing (10,000 samples).
* **Important Detail:** Used **`stratify=y`** to ensure both train and test splits retain the exact 22% delay ratio.
* **Algorithms Compared:**
  1. *Logistic Regression*: Linear baseline.
  2. *Decision Tree*: Non-linear hierarchical decision rules.
  3. *Random Forest*: Ensemble bagging of 100 trees to reduce overfitting.

### Slide 7: Model Evaluation & Results (Step 10, 11)
Show this exact comparison table:

| Model | Accuracy (%) | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 79.31% | 0.644 | 0.148 | 0.241 | 0.732 |
| **Decision Tree (Baseline)** | 80.99% | 0.735 | 0.222 | 0.341 | 0.757 |
| **Random Forest (Best)** | **81.16%** | **0.803** | **0.199** | **0.318** | **0.777** |
| **Tuned Decision Tree (GridSearch)** | 81.04% | 0.741 | 0.220 | 0.339 | 0.757 |

* **Key Takeaway:** Random Forest achieved the highest **Precision (0.803)** and highest **ROC-AUC (0.777)**. When Random Forest predicts a flight is delayed, it is correct over 80% of the time!

### Slide 8: Key Insights & Conclusion (Step 12)
* **Top 3 Delay Drivers (from Feature Importance):**
  1. `hour` & `is_evening`: Flight delays compound as the day progresses due to incoming aircraft turnaround delays.
  2. `wind_speed` & `visib`: Strong winds and low runway visibility trigger air traffic flow management programs.
  3. `carrier`: Specific airlines with tighter turnaround schedules exhibit higher delay variance.

---

## 2. Top 10 Viva / Defense Questions & Exact Answers

#### Q1: Why did you use `stratify=y` during the train-test split?
> **Answer:** *"Because our target class is imbalanced (~22% delayed and ~78% on-time). Without stratification, random sampling might give a test set with too few delayed flights. `stratify=y` guarantees that both training and testing sets maintain the exact same 22% proportion."*

#### Q2: Why is Accuracy alone not sufficient for evaluating this project?
> **Answer:** *"If a dumb model simply guessed 'On-Time' for every single flight, it would achieve 78% accuracy while failing to detect a single delayed flight! Therefore, we evaluated **Precision**, **Recall**, and **ROC-AUC** to measure the model's true ability to discriminate delayed flights."*

#### Q3: Why did you choose the Median instead of Mean to impute missing values?
> **Answer:** *"Weather and distance distributions are skewed and contain outliers (like extreme storm wind gusts or unusual long routes). The Mean is sensitive to outliers and gets pulled away from the center, whereas the Median is a robust statistic that represents the true typical value."*

#### Q4: How did you handle outliers in the dataset?
> **Answer:** *"We used domain-guided boundaries and box plots: flight distances below 50 miles or above 6,000 miles were identified as data entry glitches and filtered out. Similarly, wind speed sensor spikes above 60 mph were capped at the median."*

#### Q5: What is the difference between Logistic Regression and Random Forest here?
> **Answer:** *"Logistic Regression assumes a linear relationship between features and the log-odds of a delay. Random Forest is an ensemble of decision trees that captures complex non-linear interactions—for example, how high wind speed combined with late evening hours produces an exponential increase in delays."*

#### Q6: How does GridSearchCV work in Step 11?
> **Answer:** *"GridSearchCV tests every possible combination of specified hyperparameters (like `max_depth` and `min_samples_split`) across 3 cross-validation folds, selecting the combination that maximizes the ROC-AUC score on validation data without overfitting."*

#### Q7: What does the Confusion Matrix show?
> **Answer:** *"It breaks down predictions into 4 quadrants: True Negatives (flights correctly predicted on-time), False Positives (on-time flights wrongly flagged as delayed), False Negatives (delayed flights missed by the model), and True Positives (correctly caught delays)."*

#### Q8: What was your most valuable engineered feature?
> **Answer:** *"`is_evening` (departures between 16:00 and 21:00). Due to airline 'network ripple effects', a morning delay in one city cascades into afternoon and evening flights, making departure time the strongest single operational predictor."*

#### Q9: What is ROC-AUC?
> **Answer:** *"Receiver Operating Characteristic - Area Under Curve measures the model's ability to rank delayed flights higher than on-time flights across all probability thresholds. An AUC of 0.5 is random guessing; our Random Forest achieved 0.777, demonstrating strong classification separation."*

#### Q10: How can this model be deployed or improved in future work?
> **Answer:** *"In production, this model can be wrapped in a lightweight FastAPI service that airlines or booking platforms use to warn passengers about delay risks 4 hours before departure. Future improvements could incorporate real-time air traffic control (ATC) ground stops and live radar weather feeds."*
