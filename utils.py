"""
utils.py
Small NumPy helpers shared by transform.py and the EDA code.
"""
import numpy as np


def iqr_bounds(values, k=1.5):
    """Return (lower, upper) outlier limits using the IQR rule.

    IQR = Q3 - Q1. A value is an outlier if it is below Q1 - 1.5*IQR
    or above Q3 + 1.5*IQR.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    q1, q3 = np.percentile(arr, [25, 75])
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr
