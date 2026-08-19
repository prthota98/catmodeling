import numpy as np
import pandas as pd

from catmodeling.catxl import catxl
from catmodeling.simulate import yltsim

pd.set_option("display.max_rows", None)
pd.set_option("display.width", None)

# 1. create an example ELT
nevents = 1000
totalannualrate = 3
evid = np.arange(1, nevents + 1)
mloss = (evid.astype(float) ** 2) / 100  # max is 10k
mrate = np.full(nevents, totalannualrate / nevents)
elt = pd.DataFrame({"evid": evid, "mrate": mrate, "mloss": mloss})

# 2. example 1
print("**************************************************************")
print("Example 1: 2 years of simulation, 2 layers, detailed outputs  ")
print("**************************************************************")

# 3. simulate a 2 year YLT
nyears = 2
rng = np.random.default_rng(3)
ylt = yltsim(nyears, elt, rng=rng)

# 4. set up 2 catXL layers
limit = [2000, 4000]
deductible = [1000, 3000]
nrst = [2, 2]
premium = 1000
rst_premium_pc = [80, 90]

# 5. analyze the catXL
catxlresults = catxl(ylt, limit, deductible, nrst, premium, rst_premium_pc)

# 6. look at the results
print("\nsummary:")
print(catxlresults["summary"])
print("\nshortrecord:")
print(catxlresults["shortrecord"])
print("\nlongrecord:")
print(catxlresults["longrecord"])

# 7. example 2
print("**************************************************************")
print("Example 2: 1k years of simulation, 1 layer, summary outputs")
print("**************************************************************")
nyears = 100

# 8. simulate 2x 1k YLTs to investigate convergence
rng1 = np.random.default_rng(1)
ylt1 = yltsim(nyears, elt, rng=rng1)
rng2 = np.random.default_rng(2)
ylt2 = yltsim(nyears, elt, rng=rng2)

# 9. set up 1 catXL layer this time
limit = [2000]
deductible = [1000]
nrst = [1]
premium = 1000
rst_premium_pc = [80]

# 10. analyze the catXL and look at the summary results
print("\nylt1 summary:")
print(catxl(ylt1, limit, deductible, nrst, premium, rst_premium_pc)["summary"])
print("\nylt2 summary:")
print(catxl(ylt2, limit, deductible, nrst, premium, rst_premium_pc)["summary"])
