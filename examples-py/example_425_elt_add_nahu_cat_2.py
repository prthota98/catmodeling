import numpy as np
import pandas as pd

from catmodeling.classify import elt_add_nahu_cat

# create an elt with just wind speed
wspd = np.arange(10, 151, 10)
elt1 = pd.DataFrame({"wspd": wspd})

# call
elt2 = elt_add_nahu_cat(elt1, units="knots")

print(elt2)
