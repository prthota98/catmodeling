import pandas as pd

from catmodeling.diagnostics import ylt_diagnostics_aaeaal_change_printf
from catmodeling.simulate import yltsim

# 1. create an ELT
evid = [1, 2, 3]
mrate = [1, 1, 1]
mloss = [10, 20, 30]
elt = pd.DataFrame({"evid": evid, "mrate": mrate, "mloss": mloss})

# 2. create YLTs
longylt1 = yltsim(1000, elt)
longylt2 = yltsim(1000, elt)

# 3. call diagnostics
ylt_diagnostics_aaeaal_change_printf(longylt1, longylt2)
