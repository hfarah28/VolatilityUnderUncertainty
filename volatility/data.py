"""Strict ingestion of French daily CSV archives; returns are decimal units."""
from __future__ import annotations

import csv
import hashlib
import io
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

FACTOR_COLUMNS = ("Mkt-RF", "SMB", "HML", "RF")
INDUSTRY_COLUMNS = ("NoDur", "Durbl", "Manuf", "Enrgy", "HiTec", "Telcm",
                    "Shops", "Hlth", "Utils", "Other")
SOURCES = {
    "factors": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip",
    "industries": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_daily_CSV.zip",
}


def read_daily_archive(path: str | Path, kind: str) -> tuple[pd.DataFrame, dict]:
    """Read the first daily table only (value weighted for industries).

    Return raw-archive SHA-256 and preamble for vintage auditing. Reject missing
    sentinels rather than silently dropping dates or replacing them with zero.
    """
    if kind not in SOURCES:
        raise ValueError("unknown archive kind")
    raw = Path(path).read_bytes()
    with ZipFile(io.BytesIO(raw)) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError("expected exactly one CSV")
        lines = archive.read(names[0]).decode("utf-8-sig", errors="strict").splitlines()
    columns = FACTOR_COLUMNS if kind == "factors" else INDUSTRY_COLUMNS
    header = None
    for i, line in enumerate(lines):
        fields = tuple(x.strip() for x in next(csv.reader([line])))
        if fields == ("", *columns):
            header = i
            break
    if header is None:
        raise ValueError("expected daily table header not found")
    preamble = "\n".join(lines[:header])
    if kind == "industries" and not re.search(r"value[ -]weighted", preamble, re.I):
        raise ValueError("first industry table must be identified as value weighted")
    dates, values = [], []
    for line in lines[header + 1:]:
        row = [x.strip() for x in next(csv.reader([line]))]
        if not row or not row[0]:
            if dates:
                break
            continue
        if not re.fullmatch(r"\d{8}", row[0]):
            if dates:
                break
            raise ValueError("expected daily date")
        if len(row) != len(columns) + 1:
            raise ValueError("wrong number of daily values")
        dates.append(row[0])
        values.append([float(x) for x in row[1:]])
    if not dates:
        raise ValueError("daily table is empty")
    index = pd.to_datetime(dates, format="%Y%m%d", errors="raise")
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all() or np.isin(array, [-99.99, -999]).any():
        raise ValueError("missing or non-finite percent returns")
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("dates must be strictly increasing")
    frame = pd.DataFrame(array / 100, index=index, columns=columns)
    frame.index.name = "date"
    return frame, {"source": SOURCES[kind], "sha256": hashlib.sha256(raw).hexdigest(),
                   "member": names[0], "preamble": preamble, "rows": len(frame),
                   "start": str(index[0].date()), "end": str(index[-1].date())}


def align_returns(factors: pd.DataFrame, industries: pd.DataFrame) -> pd.DataFrame:
    """Require identical ordered dates; reconstruct market total return."""
    for frame, names in [(factors, FACTOR_COLUMNS), (industries, INDUSTRY_COLUMNS)]:
        if tuple(frame.columns) != names or frame.empty:
            raise ValueError("unexpected or empty column schema")
        if (not isinstance(frame.index, pd.DatetimeIndex) or frame.index.hasnans
                or not frame.index.is_unique or not frame.index.is_monotonic_increasing):
            raise ValueError("invalid ordered date index")
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError("non-finite returns")
    if not factors.index.equals(industries.index):
        raise ValueError("factor and industry dates do not match exactly")
    result = industries.copy()
    result.insert(0, "market", factors["Mkt-RF"] + factors["RF"])
    return result
