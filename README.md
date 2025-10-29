# 🏡 California Housing Price Prediction

This project builds a machine learning model to **predict median house values** in California using census data. It demonstrates the full end-to-end data science workflow including exploration, feature engineering, preprocessing pipelines, model evaluation anf finetuning .

---

## 📌 Project Objective

Predict **housing prices** based on geographic and demographic features. This project showcases real ML skills that employers expect such as data cleaning, handling skewed distributions, and preventing data leakage.

---

## 📂 Dataset

Source: California Housing dataset (popular regression dataset enriched with geographic info)

Features include:

* Latitude, Longitude
* Median Income
* Housing Age
* Total Rooms and Bedrooms
* Population and Households
* Target: `median_house_value`

---

## 🔍 Exploratory Data Analysis (EDA)

Key insights:

* **Median income** is the strongest predictor of house value
* Rooms, bedrooms, population, and households are strongly correlated
* Many features show **skewed distributions** → log/power transforms applied
* Outliers identified in housing density features
* Some missing values in total bedrooms → Imputed properly

Visualizations include:
✅ Histograms and skew analysis
✅ Correlation heatmap


---

## 🧠 Feature Engineering & Preprocessing

All transformations applied inside **Scikit-Learn Pipelines** to avoid leakage:

### Numeric:

* Missing values imputed (median / KNN where useful)
* Log and power transforms on skewed columns
* Scaling using **StandardScaler** or **RobustScaler**
* New ratio features (example: rooms per household)

### Categorical:

* Encoded using **OneHotEncoder**

Multiple pipeline variations were tested to compare performance.

---

## 🤖 Models Evaluated

| Model             | Technique          | Result         |
| ----------------- | ------------------ | -------------- |
| Linear Regression | Baseline           | Underfit       |
| Decision Trees    | High variance      | Overfit        |
| XGBoost           | Strong performance | Good stability |
| LightGBM ✅        | Best performance   | Best RMSE      |

---

## 🏆 Best Model Result

**Model:** LGBMRegressor
**Validation RMSE:** ~0.2478
✅ Balanced generalization
✅ Strong predictive performance
✅ Efficient training time

This model is selected as the final solution.

---

## 🚀 How to Run

1️⃣ Clone the repository
2️⃣ Open the notebook:

> “Open notebook and run cells”

Python libraries used:

* Pandas, NumPy
* Scikit-Learn
* LightGBM
* XGBoost
* Matplotlib, Seaborn

No special setup required beyond standard ML packages.

---

## 📈 Future Improvements

* Hyperparameter optimization (Bayesian or Optuna)
* Add location-based engineered features (distance to coast)
* Experiment with neural networks
* Try clustering to group similar districts

---

## 🙌 About This Project

This project is designed for:

* Recruiters evaluating practical ML experience
* The GitHub community exploring real-world regression workflows

It demonstrates strong understanding of:
✔ Machine learning pipelines
✔ Data preprocessing strategy
✔ Feature engineering impact
✔ Model evaluation and selection


