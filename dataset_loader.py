"""Shared data loader (Member 1). Usage:

    from dataset_loader import load_split, flatten
    X_train, y_train, paths = load_split("train")       # X: (N, H, W) float32 in [0,1]
    X_test,  y_test,  _     = load_split("test")
    X_imp,   y_imp,   _     = load_split("impostor")    # unknown people, for FAR / ROC
    Xf = flatten(X_train)                                # (N, H*W) for PCA

Splits: 'train', 'val', 'test', 'impostor'. Labels are FEI subject ids (1..200).
Everything is built once by the notebook and cached in data/processed/.
"""
from pathlib import Path
import numpy as np

PROC_DIR = Path("data/processed")

def load_split(name, with_detected=False):
    d = np.load(PROC_DIR / f"{name}.npz", allow_pickle=True)
    if with_detected:
        return d["X"], d["y"], d["paths"], d["detected"]
    return d["X"], d["y"], d["paths"]

def flatten(X):
    return X.reshape(len(X), -1)

def load_train_mean():
    return np.load(PROC_DIR / "train_mean_face.npy")
