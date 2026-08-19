import tempfile

from catmodeling.nahu import nahu_write_settings

ipfilename = "settings.csv"
settingsfilename = tempfile.mktemp(suffix=".csv")
rcp = 8
baseyear1 = 1900
baseyear2 = 2022
targetyear = 2099
k2020settings = "Linear and Landfall"
frequnc = "Use distribution"
quantile = 90
randomseed = 0
manual = False
manualadjustments = {"mn": 1, "sd": 0}

nahu_write_settings(
    ipfilename, settingsfilename, rcp, baseyear1, baseyear2, targetyear,
    k2020settings, frequnc, quantile, randomseed, manual, manualadjustments,
)

# not in the original R example, but printing the file's contents here
# so there's something to actually check when running this
with open(settingsfilename) as f:
    print(f.read())
