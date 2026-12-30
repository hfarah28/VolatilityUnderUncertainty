# Data acquisition and provenance

The source is the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/Ken.french/data_library.html): daily US three-factor returns and ten daily value-weighted industry portfolios. The exact archives were retrieved on 2026-12-30; both headers identify the 202610 CRSP database vintage. [Recorded provenance](data-vintage.json) includes source URLs, retrieval times, hashes, archive members, header text and date coverage. No raw returns are committed or redistributed.

Download to the ignored local data directory and validate **before** computing forecasts:

```sh
mkdir -p data
curl --fail --location --retry 1 -o data/factors.zip https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip
curl --fail --location --retry 1 -o data/industries.zip https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_daily_CSV.zip
python -m volatility.vintage --directory data --expected docs/data-vintage.json
```

The library updates its archives; a later download may have a different SHA-256. The validator rejects that mismatch rather than silently substituting a new vintage. Retain the downloaded original archives privately under applicable source terms. If the recorded vintage cannot be recovered, explicitly document the issue and freeze a new vintage before running evaluation; do not change it to obtain favorable results. Licensing/redistribution review is not a claim of permission to redistribute CRSP-derived data.

```python
from volatility.data import read_daily_archive, align_returns
factors, factor_meta = read_daily_archive("data/factors.zip", "factors")
industries, industry_meta = read_daily_archive("data/industries.zip", "industries")
returns = align_returns(factors.loc["1988":"2025"], industries.loc["1988":"2025"])
```

Both original archives had 26,360 observations spanning 1926-07-01 through 2026-10-30. The selected 1988–2025 input contains 9,572 identically ordered dates from 1988-01-04 through 2025-12-31. Parsing verified the expected columns, industry value-weighted header, numeric values, duplicate/order checks and missing sentinels; percent returns were converted to decimals. Market total return = market excess return + risk-free return. No silent inner joins. Identical dates across sources do not independently prove completeness against an exchange calendar.

This is a retrospective vintage; historical revisions and release delays mean the reserved period is not prospective. Date-span and archive validation did not inspect any reserved-period forecast outcomes. Model evaluation remains pending.
