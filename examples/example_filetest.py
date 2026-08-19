import tempfile

import pandas as pd

from catmodeling.dev import filetest

filename = tempfile.mktemp(suffix=".csv")

value = 3

pd.DataFrame({"x": [value]}).to_csv(filename, index=False)

value2 = filetest(filename)

print("temporary file name =", filename)
print("before =", value, "and after =", value2.iloc[0, 0])
