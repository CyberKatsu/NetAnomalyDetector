"""Load and clean the CICIDS2017 dataset.

Design decision: The CICIDS2017 dataset ships as eight separate CSV files,
one per day of capture.  We concatenate them into a single DataFrame so
downstream steps can treat the dataset uniformly.  Column names are
stripped of whitespace (the CSVs contain leading/trailing spaces in
several headers).

Known quirk: some rows contain ``Infinity`` or ``NaN`` in numeric
columns (e.g. *Flow Bytes/s*).  We coerce those to ``NaN`` and then
drop the affected rows — they represent a tiny fraction (<0.1 %) of
the 2.8 M total records.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CICIDS_DIR, DROP_COLUMNS, LABEL_COLUMN

logger = logging.getLogger(__name__)


def load_cicids(data_dir: Path | None = None) -> pd.DataFrame:
    """Read all CICIDS2017 CSVs from *data_dir* into one DataFrame.

    Parameters
    ----------
    data_dir:
        Directory containing the raw ``.csv`` files.  Defaults to
        ``config.CICIDS_DIR``.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with whitespace-stripped column names,
        infinite values removed, and NaN rows dropped.
    """
    data_dir = data_dir or CICIDS_DIR
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {data_dir}. "
            "Download the CICIDS2017 dataset and place the CSVs there."
        )

    frames: list[pd.DataFrame] = []
    for path in csv_files:
        logger.info("Reading %s …", path.name)
        df = pd.read_csv(path, encoding="utf-8", low_memory=False)
        # Strip whitespace from column names — CICIDS2017 headers have
        # leading spaces (e.g. " Flow Duration").
        df.columns = df.columns.str.strip()
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    logger.info("Combined shape before cleaning: %s", combined.shape)

    # Replace infinities with NaN, then drop rows that have any NaN.
    combined.replace([np.inf, -np.inf], np.nan, inplace=True)
    combined.dropna(inplace=True)
    logger.info("Shape after dropping NaN/Inf rows: %s", combined.shape)

    return combined


def split_features_labels(
    df: pd.DataFrame,
    drop_cols: list[str] | None = None,
    label_col: str = LABEL_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate feature columns from the label column.

    Parameters
    ----------
    df:
        Full DataFrame including features and labels.
    drop_cols:
        Columns to remove (identifiers, timestamps).
        Defaults to ``config.DROP_COLUMNS``.
    label_col:
        Name of the target column.

    Returns
    -------
    (X, y)
        Feature matrix and label series.
    """
    drop_cols = drop_cols or DROP_COLUMNS
    cols_to_drop = [c for c in drop_cols if c in df.columns]
    X = df.drop(columns=cols_to_drop + [label_col], errors="ignore")
    y = df[label_col]
    return X, y
