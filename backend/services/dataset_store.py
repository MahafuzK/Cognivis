
import pandas as pd


class DatasetStore:
    """Stores the currently active dataset for API requests."""

    def __init__(self):
        self.original_df = None
        self.cleaned_df = None
        self.metadata = {}

    def save_dataset(self, original_df, cleaned_df, metadata=None):
        self.original_df = original_df.copy()
        self.cleaned_df = cleaned_df.copy()
        self.metadata = metadata or {}

    def get_dataset(self):
        if self.cleaned_df is None:
            raise ValueError("No dataset has been uploaded yet.")

        return self.cleaned_df.copy()

    def get_original_dataset(self):
        if self.original_df is None:
            raise ValueError("No dataset has been uploaded yet.")

        return self.original_df.copy()

    def clear(self):
        self.original_df = None
        self.cleaned_df = None
        self.metadata = {}


dataset_store = DatasetStore()
