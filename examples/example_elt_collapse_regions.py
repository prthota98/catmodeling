import numpy as np
import pandas as pd

from catmodeling.elt import elt_collapse_regions

# create an elt
evid = [1, 2, 2, 3, 3, 3, 4, 4, 4, 4]  # evid is required
mloss = np.full(10, 1)  # mloss is not required, but is processed intelligently
jim = np.arange(1000, 1010)  # jim is not required, but is copied because we specify that
bob = np.arange(2000, 2010)

elt1 = pd.DataFrame({"evid": evid, "mloss": mloss, "jim": jim, "bob": bob})
elt2 = elt_collapse_regions(elt1, columns2copy=["jim"], verbose=True)

print("elt1=")
print(elt1)
print("elt2=")
print(elt2)
