"""Shared train/inference feature engineering for the original Titanic model.

Fit learns only training-partition statistics. Transform never refits them.
The fixed encoded column order is retained from the original project.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

RAW_FEATURES = ["Pclass", "Age", "SibSp", "Parch", "Fare", "Sex", "Embarked", "Title"]
TRAIN_FEATURES = [*RAW_FEATURES[:-1], "Name"]
FEATURE_ORDER = ["Pclass", "Age", "SibSp", "Parch", "Fare", "Sex_Encoded",
                 "Embarked_C", "Embarked_Q", "Embarked_S", "Title_Master",
                 "Title_Miss", "Title_Mr", "Title_Mrs", "Title_Rare"]
TITLE_MAPPING = {"Mr":"Mr", "Miss":"Miss", "Mrs":"Mrs", "Master":"Master",
                 "Mlle":"Miss", "Ms":"Miss", "Mme":"Mrs"}
SEX_MAPPING = {"male": 0, "female": 1}


class TitanicPreprocessor(TransformerMixin, BaseEstimator):
    """Title-based imputation, IQR capping and fixed categorical encoding."""

    @staticmethod
    def _prepare(X):
        df = X.copy()
        if "Title" not in df.columns:
            df["Title"] = df["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
        df["Title"] = df["Title"].map(TITLE_MAPPING).fillna("Rare")
        return df[RAW_FEATURES].copy()

    def _impute(self, df):
        df = df.copy()
        df["Age"] = df["Age"].fillna(df["Title"].map(self.age_by_title_)).fillna(self.age_median_)
        df["Fare"] = df["Fare"].fillna(self.fare_median_)
        df["Embarked"] = df["Embarked"].fillna(self.embarked_mode_)
        return df

    def fit(self, X, y=None):
        df = self._prepare(X)
        self.age_by_title_ = df.groupby("Title")["Age"].median().to_dict()
        self.age_median_ = float(df["Age"].median())
        self.fare_median_ = float(df["Fare"].median())
        mode = df["Embarked"].mode()
        if not np.isfinite(self.age_median_) or not np.isfinite(self.fare_median_) or mode.empty:
            raise ValueError("Training data must contain observed Age, Fare, and Embarked values.")
        self.embarked_mode_ = mode.iloc[0]
        clean = self._impute(df)
        self.bounds_ = {}
        for col in ("Age", "Fare"):
            q1, q3 = clean[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            self.bounds_[col] = (max(0.0, float(q1 - 1.5 * iqr)) if col == "Age" else 0.0,
                                 float(q3 + 1.5 * iqr))
        return self

    def transform(self, X):
        check_is_fitted(self, "bounds_")
        df = self._impute(self._prepare(X))
        for col, (lo, hi) in self.bounds_.items():
            df[col] = df[col].clip(lower=lo, upper=hi)
        out = df[["Pclass", "Age", "SibSp", "Parch", "Fare"]].copy()
        out["Sex_Encoded"] = df["Sex"].map(SEX_MAPPING)
        for value in ("C", "Q", "S"):
            out[f"Embarked_{value}"] = (df["Embarked"] == value).astype(int)
        for value in ("Master", "Miss", "Mr", "Mrs", "Rare"):
            out[f"Title_{value}"] = (df["Title"] == value).astype(int)
        out = out[FEATURE_ORDER].astype(float)
        if not np.isfinite(out.to_numpy()).all():
            raise ValueError("Missing or invalid model features after preprocessing.")
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_ORDER, dtype=object)
