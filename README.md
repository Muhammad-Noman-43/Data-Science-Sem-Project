# Campus Sports Activity

This project uses the supplied campus sports observations to predict the most
likely activity for a date, ground, time slot, and expected headcount.

## Project files

- `uet_peshawar_sports_observations.csv` is the original 42-row field log.
- `generate_synthetic_data.py` creates synthetic examples from that field log.
- `synthetic_sports_observations.csv` is the synthetic dataset used to train
  and score the models.
- `sports_model_training.ipynb` contains the beginner-friendly model training
  steps and saves `sports_models.pkl`.
- `sports_data.py` has small functions for reading the original data and
  preparing prediction inputs.
- `app.py` displays the original observations and loads saved models.
- `.streamlit/config.toml` sets the dashboard color theme.

## Run the project

Install the requirements:

```text
python -m pip install -r requirements.txt
```

If you want to recreate the synthetic dataset, run:

```text
python generate_synthetic_data.py
```

Open `sports_model_training.ipynb` and run each code cell from top to bottom.
The notebook trains the three models and saves `sports_models.pkl`. Then start
the dashboard:

```text
streamlit run app.py
```

The app loads the saved models. It does not train them when the app starts or
when the page refreshes. Run the notebook again only when you want to update
the saved models.

## How the synthetic data is used

The synthetic CSV is made by sampling rows from the original observations and
changing the student count by a small amount. It keeps the original activity,
date, time slot, and ground values.

The notebook trains and evaluates models using a split of this synthetic
dataset. Since these generated rows come from the original field log, the
scores are practice comparisons and should not be treated as independent
proof that a model will predict future real observations well.

The dashboard still reads and displays only
`uet_peshawar_sports_observations.csv`. Synthetic examples are used for model
training, not shown as collected field observations.

## Models

The models predict `dominant_activity`. Their inputs are weekday, time slot,
ground code, and student count. `pandas.get_dummies` changes text categories
into numeric columns so scikit-learn can use them.

- **Logistic Regression** uses `max_iter=1000`, the maximum number of steps
  allowed while fitting.
- **Decision Tree** uses `max_depth=5`, limiting the number of question levels
  in the tree.
- **Random Forest** uses `n_estimators=100` trees and `max_depth=5` for each
  tree.
- `random_state=42` makes the data split and tree results repeatable.

Accuracy is the share of correct predictions. Weighted F1 combines precision
and recall while considering how many examples each activity has. The
confusion matrix shows actual activities against predicted activities.

The saved models use Python pickle format. Only load `sports_models.pkl` if it
was created by this project's training notebook.
