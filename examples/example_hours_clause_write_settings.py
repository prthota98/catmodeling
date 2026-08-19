import tempfile

from catmodeling.hours_clause import hours_clause_write_settings

# 1. make filenames
ipfilename = tempfile.mktemp(suffix=".csv")
opfilename = tempfile.mktemp(suffix=".csv")
settingsfilename = tempfile.mktemp(suffix=".csv")

# 2. hc settings
time = 1
distance = 2

# 3. call the routine
hours_clause_write_settings(ipfilename, settingsfilename, opfilename, time, distance)

# 4. have a look at the file it produced
# (printed as raw text rather than via a csv reader: the settings file isn't
# really tabular, e.g. its first line has no comma, so R's own read.csv on it
# is a bit of an edge case not worth replicating here)
with open(settingsfilename) as f:
    print(f.read())
