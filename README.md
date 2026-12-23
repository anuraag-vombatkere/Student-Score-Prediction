# Student Score Prediction

Predicting a student's score from hours studied with linear regression.

## How it works

1. Loads `student_scores.csv` (25 rows) with pandas.
2. Holds back 40% of the data for testing.
3. Fits a scikit-learn `LinearRegression` model on the rest.
4. Plots the predictions against the actual values with Matplotlib.

## Result

On the 10 held-out rows, the model scores **R² = 0.95**, with a mean absolute error of about 4.3 marks.

The dataset is very small and uses one feature, so the result shows a trend and shouldn't be used to judge real students.

## Run it

```bash
pip install numpy pandas matplotlib scikit-learn
python main.py
```
