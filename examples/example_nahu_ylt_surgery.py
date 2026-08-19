# This long example gives a complete end-to-end example of how to adjust a
# hurricane ylt for climate change.
# It uses either surgery, or surgery with groups (according to the settings below).
#
# Here's roughly what it does:
# -creates a ylt
# -sets up some parameters that define climate change adjustments
#  (years, scenarios, etc)
# -sets up some parameters that define what outputs to look at
# -and then adjusts the ylt nylt times, so we can see the variability in the
#  effect of the adjustments
# -it also processes the adjusted ylts, and processes and prints the results in
#  nice format to screen and files

import tempfile

import numpy as np
import pandas as pd

from catmodeling.diagnostics import (
    bootstrap_ep_uncertainty,
    make_2_ep_by_sorting,
    writeNresults2csv,
    ylt_diagnostics_aaeaal,
    ylt_diagnostics_aaeaal_by_catf,
    ylt_diagnostics_loss_thresholds,
)
from catmodeling.nahu import nahu_ylt_surgery
from catmodeling.ylt import ylt_long2short

# 1. make the input ylt csv file:
# -3 years, 4 events
# -wspd, lats and lons will be used to generate appropriate rate adjustments
print("1. make the input ylt csv file")
year = [1, 1, 2, 3]
evid = [12, 34, 56, 78]
loss = [10, 20, 30, 40]
wspd = [60, 90, 120, 150]
lflat = [34.779, 29.855, 28.891, 28.83]
lflon = [-76.596, -84.174, -95.425, -95.515]
df = pd.DataFrame({
    "year": year, "evid": evid, "loss": loss,
    "wspd": wspd, "lflat": lflat, "lflon": lflon,
})
ipfilename = tempfile.mktemp(suffix=".csv")
df.to_csv(ipfilename, index=False)

# 2. specify the filenames, and nyearsinylt
print("2. specify the filenames etc")
results_Nx_opfilename = tempfile.mktemp(suffix=".csv")
settingsfilename = tempfile.mktemp(suffix=".csv")
nyearsinylt = 4
# the nyearsinylt variable forces the code to understand that the ylt represents
# e.g. 50k years, even if year 50k is missing, which it might be in some ylts,
# if there are no events in that year

# 3. set the other settings (scenarios, etc)
print("3. adjustment settings")
type_of_analysis = "notgroups"
nylt = 1
rcp = 8
baseyear1 = 1900
baseyear2 = 2022
targetyear = 2099
k2020settings = "Linear and Landfall"
frequnc = "Use distribution"
quantile = 90
units = "mph"
randomseed = 0
manual = False
mn = [1, 1, 1.1, 1.2, 1.3, 1.4, 1.5]  # note that it has 7 values, for cat -1 to cat 5
sd = [0, 0, 0, 0, 0, 0, 0]
manualadjustments = {"mn": mn, "sd": sd}

# 4. output analysis settings
print("4. output analysis settings")
onemillion = 1_000_000
lossthresholds = [0 * onemillion, 30 * onemillion]
maxnumberevents = 12
countequalto = True
rps = [2, 5]
probs = np.round(100 / np.array(rps, dtype=float), 1)
nrp = len(rps)
mincat = 0
maxcat = 5
ncat = 1 + maxcat - mincat
ncatp1 = ncat + 1
nbs = 100
nlossthresholds = len(lossthresholds)

# 5. output analysis arrays
print("5. output analysis arrays")
aal = np.zeros((2, nylt))
pcaal = np.zeros(nylt)
aalbc = np.zeros((2, nylt, ncatp1))
pcaalbc = np.zeros((nylt, ncatp1))
aae = np.zeros((2, nylt))
pcaae = np.zeros(nylt)
aaebc = np.zeros((2, nylt, ncatp1))
pcaaebc = np.zeros((nylt, ncatp1))
nbc = np.zeros((2, nylt, ncatp1))
aep = np.zeros((2, nylt, nrp))
daep = np.zeros((nylt, nrp))
oep = np.zeros((2, nylt, nrp))
doep = np.zeros((nylt, nrp))
thresholdcounts = np.zeros((2, nylt, nlossthresholds, maxnumberevents + 1))

# 6. loop to generate the new ylts
print("6. loop to generate the new ylts")
bsaepsd = None
bsoepsd = None
for iylt in range(nylt):
    print(f"running version: {iylt + 1}")
    randomseed = iylt + 1

    ylt_opfilename = tempfile.mktemp(suffix=".csv")
    results_1x_opfilename = tempfile.mktemp(suffix=".csv")

    print("...calling nahu_ylt_surgery")
    # this is where the actual adjustment takes place, given all the settings
    bothylts = nahu_ylt_surgery(
        type_of_analysis=type_of_analysis,
        ipfilename=ipfilename, settingsfilename=settingsfilename,
        ylt_opfilename=ylt_opfilename, results_opfilename="", nyearsinylt=nyearsinylt,
        rcp=rcp, baseyear1=baseyear1, baseyear2=baseyear2, targetyear=targetyear,
        k2020settings=k2020settings, frequnc=frequnc, quantile=quantile, units=units,
        randomseed=randomseed, manual=manual, manualadjustments=manualadjustments,
        mincat=mincat, maxcat=maxcat, test=False, verbose=True,
    )
    print("...back from nahu_ylt_surgery")

    # for each iteration, extract and store what we need for the output file

    # make short ylts
    longylt1 = bothylts["longylt1"]
    longylt2 = bothylts["longylt2"]
    shortylt1 = ylt_long2short(longylt1)
    shortylt2 = ylt_long2short(longylt2)

    # bootstrap uncertainty on the base ylt (only needs doing once)
    if iylt == 0:
        # R continues its single global RNG stream here; we use a fresh one
        # seeded off the run's randomseed instead, since our routines take
        # an explicit rng rather than relying on global state
        bs_rng = np.random.default_rng(randomseed)
        bsaepsd = bootstrap_ep_uncertainty(shortylt1["loss_in_year"], nbs, rps, rng=bs_rng)
        bsoepsd = bootstrap_ep_uncertainty(shortylt1["max_loss_in_year"], nbs, rps, rng=bs_rng)

    # aae and aal diagnostics
    aae[0, iylt] = ylt_diagnostics_aaeaal(longylt1)["AAE"]
    aae[1, iylt] = ylt_diagnostics_aaeaal(longylt2)["AAE"]
    pcaae[iylt] = round(100 * (aae[1, iylt] - aae[0, iylt]) / aae[0, iylt], 2)
    aal[0, iylt] = ylt_diagnostics_aaeaal(longylt1)["AAL"]
    aal[1, iylt] = ylt_diagnostics_aaeaal(longylt2)["AAL"]
    pcaal[iylt] = round(100 * (aal[1, iylt] - aal[0, iylt]) / aal[0, iylt], 2)

    # aae and aal diagnostics by cat
    aaeaalbc1 = ylt_diagnostics_aaeaal_by_catf(longylt1, mincat=mincat, maxcat=maxcat)
    aaeaalbc2 = ylt_diagnostics_aaeaal_by_catf(longylt2, mincat=mincat, maxcat=maxcat)
    # aae by cat
    aaebc[0, iylt, :] = np.round(aaeaalbc1["AAEbycat"], 2)
    aaebc[1, iylt, :] = np.round(aaeaalbc2["AAEbycat"], 2)
    nbc[0, iylt, :] = aaeaalbc1["Nbycat"]
    nbc[1, iylt, :] = aaeaalbc2["Nbycat"]
    with np.errstate(divide="ignore", invalid="ignore"):
        pcaaebc[iylt, :] = np.round(
            100 * (aaeaalbc2["AAEbycat"] - aaeaalbc1["AAEbycat"]) / aaeaalbc1["AAEbycat"], 1
        )
        # aal by cat
        aalbc[0, iylt, :] = np.round(aaeaalbc1["AALbycat"], 0)
        aalbc[1, iylt, :] = np.round(aaeaalbc2["AALbycat"], 0)
        pcaalbc[iylt, :] = np.round(
            100 * (aaeaalbc2["AALbycat"] - aaeaalbc1["AALbycat"]) / aaeaalbc1["AALbycat"], 1
        )

    # calculate AEPs
    aep[:, iylt, :] = make_2_ep_by_sorting(shortylt1["loss_in_year"], shortylt2["loss_in_year"], rps)
    with np.errstate(divide="ignore", invalid="ignore"):
        daep[iylt, :] = np.round(100 * (aep[1, iylt, :] - aep[0, iylt, :]) / aep[0, iylt, :], 1)

    # calculate OEPs
    oep[:, iylt, :] = make_2_ep_by_sorting(
        shortylt1["max_loss_in_year"], shortylt2["max_loss_in_year"], rps
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        doep[iylt, :] = np.round(100 * (oep[1, iylt, :] - oep[0, iylt, :]) / oep[0, iylt, :], 1)

    # number of years with n events greater than x loss
    thresholdcounts[0, iylt, :, :] = ylt_diagnostics_loss_thresholds(
        longylt1, lossthresholds, maxnumberevents, countequalto
    )
    thresholdcounts[1, iylt, :, :] = ylt_diagnostics_loss_thresholds(
        longylt2, lossthresholds, maxnumberevents, countequalto
    )

    # write results for each ylt separately, just in case you need that
    with open(results_1x_opfilename, "w") as f:
        writeNresults2csv(
            nyearsinylt, mincat, maxcat, nrp, nylt, maxnumberevents, bsaepsd, bsoepsd,
            aal, pcaal, aalbc, pcaalbc,
            aae, pcaae, aaebc, pcaaebc,
            nbc,
            probs, rps, aep, daep, oep, doep, lossthresholds, thresholdcounts,
            justone=True, iylt=iylt, file=f,
        )
    # not in the original R example, but printing the file's contents here so
    # there's something to actually check when running this
    print(f"--- contents of results_1x_opfilename (run {iylt + 1}) ---")
    with open(results_1x_opfilename) as f:
        print(f.read())

# write results for all ylts together into one file...this is the main output
with open(results_Nx_opfilename, "w") as f:
    writeNresults2csv(
        nyearsinylt, mincat, maxcat, nrp, nylt, maxnumberevents, bsaepsd, bsoepsd,
        aal, pcaal, aalbc, pcaalbc,
        aae, pcaae, aaebc, pcaaebc,
        nbc,
        probs, rps, aep, daep, oep, doep, lossthresholds, thresholdcounts,
        justone=False, iylt=999, file=f,
    )
print("--- contents of results_Nx_opfilename (all runs) ---")
with open(results_Nx_opfilename) as f:
    print(f.read())
