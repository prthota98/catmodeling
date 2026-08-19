import pandas as pd

from catmodeling.ylt import ylt_long2short

# 1. create a long YLT with cat
print("1. make the longylt:")
year = [1, 1, 1, 2, 4, 5, 6, 7, 8, 8]
loss = list(range(10, 56, 5))
cat = list(range(1, 11))
longylt = pd.DataFrame({"year": year, "loss": loss, "cat": cat})
print(longylt)

# 2. make the shortylt
print("2. make the shortylt:")
shortylt = ylt_long2short(longylt, nyearsinylt=10)
print(shortylt)

# 3. make the shortylt without zero-event years
print("3. make the shortylt (zeroeventyearsincluded=False):")
shortylt_no_zeros = ylt_long2short(longylt, zeroeventyearsincluded=False)
print(shortylt_no_zeros)