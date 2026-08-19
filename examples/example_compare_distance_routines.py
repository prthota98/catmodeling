import pandas as pd

from catmodeling.hours_clause import compare_distance_routines

# 1. make longylt
print("1. make longylt:")
year = [1, 1, 1]
lon = [-111.8817, -111.1963, -119.891]
lat = [35.1067, 31.4196, 39.3254]
longylt = pd.DataFrame({"year": year, "lon": lon, "lat": lat})

# 2. run
compare_distance_routines(longylt)
