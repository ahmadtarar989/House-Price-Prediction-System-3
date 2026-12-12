"""
data.py  -  data side of Phase 3 (PyTorch)

    cleaned_listings.csv  (output of the Phase-1/2 ETL)
        -> load_dataset()      read the CSV and check that the needed columns exist
        -> split_indices()     train / validation / test (random, fixed seed)
        -> Preprocessor        log1p, standard scaling, one-hot zip code. FITTED ON TRAIN ONLY
        -> HouseDataset        torch Dataset: one row -> (features, target)
        -> DataLoader          groups rows into batches of tensors

The target is log(price), then standardised (minus the train mean, divided by the train std):
  - prices are right-skewed and an error of $50,000 matters more on a $200,000 house than on a
    $2,000,000 house, so the model should make relative errors  -> log
  - the network starts with outputs near 0, so a target around 0 with spread 1 gives a sensible
    first loss and stable learning                                -> standardise
"""
import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from config import (CATEGORICAL_FEATURES, LOG_FEATURES, NUMERIC_FEATURES, PROCESSED_CSV, SEED,
                    SPLIT, TARGET)


# ---------------------------------------------------------------- 1. load
def load_dataset(path=PROCESSED_CSV):
    """Read the cleaned CSV written by the ETL (zip_code stays text)."""
    if not path.exists():
        raise FileNotFoundError("cleaned_listings.csv not found. Run the pipeline first: python main.py etl")
    df = pd.read_csv(path, dtype={"zip_code": str})
    needed = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"cleaned_listings.csv has no column(s) {missing}. The CSV is from an older "
                         f"pipeline version - run the pipeline again: python main.py etl")
    return df


def data_fingerprint(path=PROCESSED_CSV):
    """md5 of the CSV file. The ETL takes a NEW random sample on every run, so the fingerprint
    tells us exactly which data a model was trained on."""
    return hashlib.md5(path.read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- 2. split
def split_indices(n, split=SPLIT, seed=SEED):
    """Random train / validation / test row numbers. Same seed -> same split every time."""
    order = np.random.default_rng(seed).permutation(n)
    n_train = int(n * split[0])
    n_val = int(n * split[1])
    return order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]


# ---------------------------------------------------------------- 3. preprocessing
class Preprocessor:
    """Turns raw house rows into the float table the network reads.

    fit()       learns means / standard deviations / zip codes from the TRAIN rows only.
                (If validation or test rows were used, information from them would leak into training.)
    transform() applies exactly the same steps to any rows (train, validation, test, a new house).
    to_dict()   / from_dict()  save and reload it, because a model is useless without the same
                preprocessing at prediction time. MLflow stores this as an artifact.
    """

    def __init__(self):
        self.numeric = list(NUMERIC_FEATURES)
        self.log_cols = list(LOG_FEATURES)
        self.zip_codes = []
        self.mean = {}
        self.std = {}
        self.target_mean = 0.0       # of log(price), train rows
        self.target_std = 1.0

    @property
    def feature_names(self):
        return self.numeric + [f"zip_{z}" for z in self.zip_codes]

    @property
    def n_features(self):
        return len(self.numeric) + len(self.zip_codes)

    def _numeric_table(self, df):
        x = df[self.numeric].astype(float).copy()
        for col in self.log_cols:
            x[col] = np.log1p(x[col])
        return x

    def fit(self, df):
        x = self._numeric_table(df)
        self.mean = {c: float(x[c].mean()) for c in self.numeric}
        self.std = {c: float(x[c].std()) or 1.0 for c in self.numeric}     # 1.0 if a column is constant
        self.zip_codes = sorted(df["zip_code"].astype(str).unique())
        log_price = np.log(df[TARGET].astype(float))
        self.target_mean, self.target_std = float(log_price.mean()), float(log_price.std())
        return self

    def encode_target(self, price):
        """price in dollars -> the number the network learns (standardised log price)."""
        return (np.log(np.asarray(price, dtype=float)) - self.target_mean) / self.target_std

    def decode_target(self, value):
        """network output -> price in dollars."""
        return np.exp(np.asarray(value, dtype=float) * self.target_std + self.target_mean)

    def transform(self, df):
        x = self._numeric_table(df)
        for col in self.numeric:
            x[col] = (x[col] - self.mean[col]) / self.std[col]
        zips = df["zip_code"].astype(str).to_numpy()
        onehot = (zips[:, None] == np.array(self.zip_codes)[None, :]).astype(np.float32)   # unseen zip -> all zeros
        return np.hstack([x.to_numpy(dtype=np.float32), onehot])

    def to_dict(self):
        return {"numeric": self.numeric, "log_cols": self.log_cols, "zip_codes": self.zip_codes,
                "mean": self.mean, "std": self.std, "target": "standardised log(price)",
                "target_mean": self.target_mean, "target_std": self.target_std}

    @classmethod
    def from_dict(cls, d):
        p = cls()
        p.numeric, p.log_cols, p.zip_codes = d["numeric"], d["log_cols"], d["zip_codes"]
        p.mean, p.std = d["mean"], d["std"]
        p.target_mean, p.target_std = d["target_mean"], d["target_std"]
        return p

    def save(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


# ---------------------------------------------------------------- 4. Dataset and DataLoader
class HouseDataset(Dataset):
    """A torch Dataset only has to answer two questions:
        len(dataset)      how many houses?
        dataset[i]        give me house i  ->  (features, target)
    The DataLoader then calls dataset[i] many times and stacks the answers into one batch.
    """

    def __init__(self, features, targets):
        self.x = torch.as_tensor(features, dtype=torch.float32)                       # [N, n_features]
        self.y = torch.as_tensor(targets, dtype=torch.float32).reshape(-1, 1)         # [N, 1]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]          # shapes [n_features] and [1]


@dataclass
class DataBundle:
    """Everything the training code needs about the data."""
    train: HouseDataset
    val: HouseDataset
    test: HouseDataset
    preprocessor: Preprocessor
    info: dict                               # rows, split sizes, fingerprint ... (logged to MLflow)


def build_data(df=None, seed=SEED):
    """CSV -> split -> fit preprocessing on train -> three HouseDatasets."""
    df = load_dataset() if df is None else df
    train_idx, val_idx, test_idx = split_indices(len(df), seed=seed)

    pre = Preprocessor().fit(df.iloc[train_idx])                  # fitted on TRAIN rows only

    def make(idx):
        part = df.iloc[idx]
        return HouseDataset(pre.transform(part), pre.encode_target(part[TARGET]))

    info = {"data_rows": int(len(df)), "n_train": int(len(train_idx)), "n_val": int(len(val_idx)),
            "n_test": int(len(test_idx)), "n_features": int(pre.n_features),
            "n_zip_codes": int(len(pre.zip_codes)), "split_seed": int(seed),
            "data_md5": data_fingerprint()}
    return DataBundle(make(train_idx), make(val_idx), make(test_idx), pre, info)


def make_loader(dataset, batch_size, shuffle, seed=SEED):
    """DataLoader = batching + (for training) reshuffling every epoch.
    The seeded generator makes the shuffle order repeatable, so the same settings give the same result."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=int(batch_size), shuffle=shuffle, generator=generator)
