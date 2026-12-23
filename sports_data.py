"""Small helpers used by the notebook and Streamlit app."""

import os

import pandas as pd


def project_data_path(file_name):
    """Return a path to a project file."""
    folder = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(folder, file_name)


def load_observations(file_path):
    """Read the original observations CSV."""
    return pd.read_csv(file_path)


def create_features(data):
    """Select the input columns and get weekday names from the date."""
    features = data[["time_slot", "ground_code", "student_count"]].copy()
    features["day_of_week"] = pd.to_datetime(data["date"]).dt.day_name()
    return features[["day_of_week", "time_slot", "ground_code", "student_count"]]
