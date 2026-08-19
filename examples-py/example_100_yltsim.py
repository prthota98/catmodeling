import numpy as np
import pandas as pd

from catmodeling.simulate import yltsim
from catmodeling.ylt import ylt_long2short

# create an elt with 3 rows
rng = np.random.default_rng(1)

# essential parameters
evid = [1000, 1001, 1002]
mrate = [0.1, 0.2, 0.3]
mloss = [100, 200, 300]

# optional parameters
wspd = [50, 51, 52]  # testing copying extra columns
region = ["A", "B", "C"]

# make the input elt
elt = pd.DataFrame({"evid": evid, "mrate": mrate, "mloss": mloss, "wspd": wspd, "region": region})
print(elt)

# and simulate a ylt with 5 years
longylt = yltsim(5, elt, columns2copy=["wspd", "region"], rng=rng)

print("Here's the simulated long ylt:")
print(longylt)

shortylt = ylt_long2short(longylt, nyearsinylt=5)

print("And here's a short ylt derived from it:")
print(shortylt)
