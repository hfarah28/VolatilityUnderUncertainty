# Data acquisition and provenance

Obtain the daily US three-factor file and ten industry portfolios from the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/Ken.french/data_library.html). Use the CSV ZIP archives linked in `volatility/data.py`. Do not commit them or redistribute raw returns. Record the actual UTC retrieval time, URL, archive SHA-256 and header vintage in a local provenance manifest. Historical revisions and release delays mean the reserved period is retrospective, not prospective.

```python
from volatility.data import read_daily_archive, align_returns
factors, factor_meta = read_daily_archive("data/factors.zip", "factors")
industries, industry_meta = read_daily_archive("data/industries.zip", "industries")
returns = align_returns(factors.loc["1988":"2025"], industries.loc["1988":"2025"])
```

Inspect date spans, missing values and schema before aligning; no silent inner joins. The first industry table must be identified as value-weighted. Values in the archives are percentages; parsing converts to decimal returns after rejecting missing sentinels. Market total return = market excess return + risk-free return. Parser currently tested using synthetic fixtures, not the live archives. Real archive retrieval and licensing review are pending. Do not inspect reserved forecast outcomes before specification lock.
