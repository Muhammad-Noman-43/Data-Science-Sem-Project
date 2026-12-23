"""Create a larger copy of the observations with small count changes."""

import numpy as np
import pandas as pd

from sports_data import project_data_path


original_file = project_data_path("uet_peshawar_sports_observations.csv")
synthetic_file = project_data_path("synthetic_sports_observations.csv")

# Sample existing rows three times with replacement.
original_data = pd.read_csv(original_file)
synthetic_data = original_data.sample(
    frac=3,
    replace=True,
    random_state=2026,
).reset_index(drop=True)

# Change only the people count by a small amount. Activity labels stay known.
np.random.seed(2026)
count_changes = np.random.randint(-2, 3, len(synthetic_data))
synthetic_data["student_count"] = (
    synthetic_data["student_count"] + count_changes
).clip(lower=0)

synthetic_data.to_csv(synthetic_file, index=False)
print("Saved", len(synthetic_data), "synthetic rows to", synthetic_file)
