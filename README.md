# catmodeling

Manipulation of catastrophe model outputs, including simulating year loss tables (YLTs) from event loss tables (ELTs), adjusting the frequencies of events in YLTs to create new YLTs, applying catastrophe excess of loss contracts (catXL), applying hours clauses, and calculating diagnostics such as average annual loss and exceedance probability curves.

Frequency adjustment routines are based on Jewson, S. (2023), "A new simulation algorithm for more precise estimates of change in catastrophe risk models, with application to hurricanes and climate change" (doi:10.1007/s00477-023-02409-0).

## Installation

```bash
pip install catmodeling
```

## Usage

```python
import numpy as np
import pandas as pd
from catmodeling.simulate import yltsim

# an event loss table (ELT): one row per possible event
elt = pd.DataFrame({
    "evid": [1, 2, 3],
    "mrate": [0.1, 0.05, 0.02],       # annual occurrence rate
    "mloss": [1_000_000, 5_000_000, 20_000_000],  # mean loss
})

# simulate a 1,000-year year loss table (YLT) from it
longylt = yltsim(nyearsinylt=1000, elt=elt, rng=np.random.default_rng(0))
print(longylt.head())
```

More examples covering the full pipeline (frequency adjustment, catXL layer pricing, hours clauses, and diagnostics) are in the `examples/` directory.

## Attribution

The original methodology and R implementation (`catmodeling`, available on [CRAN](https://cran.r-project.org/package=catmodeling) and [GitHub](https://github.com/stephenjewson/catmodeling)) are by Stephen Jewson. This package is a Python implementation of that methodology, developed by Prasad Thota.

## License

AGPL-3.0-or-later, consistent with the original R package.