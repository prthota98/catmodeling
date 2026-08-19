import numpy as np
import pandas as pd
from scipy.stats import norm

from catmodeling.checks import input_checks
from catmodeling.classify import ylt_add_cat_2_longylt
from catmodeling.diagnostics import (
    ylt_diagnostics_aaeaal_by_cat_change_printf,
    ylt_diagnostics_aaeaal_change_printf,
    ylt_diagnostics_aaeaal_printf,
    ylt_rate_adjustments_cat_2_row,
    ylt_rate_adjustments_catreg_2_row,
)
from catmodeling.regions import ylt_add_region_2_longylt
from catmodeling.simulate import yltsurgery, yltsurgery_groups


def nahu_define_gmst_scenarios(verbose: bool = False) -> np.ndarray:
    """Return 4 GMST (global mean surface temperature) scenarios, for RCP 2.6/4.5/6.0/8.5.

    Derived from CMIP, covering 1880-2100 (Jewson (2021), JAMC paper).
    Returns a (4, 221) array, one row per scenario.
    """
    nrcps = 4
    nyears = 221
    gmst = np.zeros((nrcps, nyears))

    gmst[0, :] = [-0.16, -0.08, -0.1, -0.16, -0.28, -0.32, -0.3, -0.35, -0.16, -0.1, -0.35, -0.22, -0.27, -0.31, -0.3, -0.22, -0.11, -0.11, -0.26, -0.17, -0.08, -0.15, -0.28, -0.37, -0.47, -0.26, -0.22, -0.39, -0.43, -0.48, -0.43, -0.44, -0.36, -0.34, -0.15, -0.14, -0.36, -0.46, -0.29, -0.27, -0.27, -0.19, -0.28, -0.26, -0.27, -0.22, -0.1, -0.22, -0.2, -0.36, -0.16, -0.1, -0.16, -0.29, -0.13, -0.2, -0.15, -0.03, -0.01, -0.02, 0.13, 0.19, 0.07, 0.09, 0.2, 0.09, -0.07, -0.03, -0.11, -0.11, -0.17, -0.07, 0.01, 0.08, -0.13, -0.14, -0.19, 0.05, 0.06, 0.03, -0.02, 0.06, 0.04, 0.05, -0.2, -0.11, -0.06, -0.02, -0.08, 0.05, 0.02, -0.08, 0.01, 0.16, -0.07, -0.01, -0.1, 0.18, 0.07, 0.16, 0.26, 0.32, 0.14, 0.31, 0.15, 0.11, 0.18, 0.32, 0.38, 0.27, 0.45, 0.4, 0.22, 0.23, 0.32, 0.45, 0.33, 0.47, 0.61, 0.39, 0.39, 0.54, 0.63, 0.62, 0.54, 0.68, 0.64, 0.66, 0.54, 0.66, 0.72, 0.61, 0.64, 0.68, 0.75, 0.9, 1.02, 0.92, 0.85, 0.98, 0.909014286, 0.938814286, 0.999714286, 1.034314286, 1.009714286, 1.020014286, 1.040914286, 1.068614286, 1.072114286, 1.095114286, 1.100414286, 1.099014286, 1.118514286, 1.133414286, 1.135314286, 1.168814286, 1.200414286, 1.205414286, 1.227214286, 1.212614286, 1.243014286, 1.270114286, 1.250114286, 1.254514286, 1.265814286, 1.263314286, 1.294714286, 1.289814286, 1.314214286, 1.322514286, 1.315614286, 1.276314286, 1.302414286, 1.318414286, 1.312014286, 1.317914286, 1.341214286, 1.297414286, 1.308514286, 1.314614286, 1.327814286, 1.335814286, 1.331214286, 1.318014286, 1.289714286, 1.334414286, 1.323914286, 1.316614286, 1.300214286, 1.302414286, 1.303114286, 1.311014286, 1.283914286, 1.293814286, 1.296914286, 1.316614286, 1.306314286, 1.290614286, 1.288814286, 1.272114286, 1.264614286, 1.262514286, 1.290514286, 1.285114286, 1.267214286, 1.267414286, 1.294314286, 1.315614286, 1.310314286, 1.283914286, 1.296614286, 1.281214286, 1.301014286, 1.300114286, 1.303114286, 1.286714286, 1.297514286, 1.312114286, 1.276714286, 1.281414286, 1.276414286]

    gmst[1, :] = [-0.16, -0.08, -0.1, -0.16, -0.28, -0.32, -0.3, -0.35, -0.16, -0.1, -0.35, -0.22, -0.27, -0.31, -0.3, -0.22, -0.11, -0.11, -0.26, -0.17, -0.08, -0.15, -0.28, -0.37, -0.47, -0.26, -0.22, -0.39, -0.43, -0.48, -0.43, -0.44, -0.36, -0.34, -0.15, -0.14, -0.36, -0.46, -0.29, -0.27, -0.27, -0.19, -0.28, -0.26, -0.27, -0.22, -0.1, -0.22, -0.2, -0.36, -0.16, -0.1, -0.16, -0.29, -0.13, -0.2, -0.15, -0.03, -0.01, -0.02, 0.13, 0.19, 0.07, 0.09, 0.2, 0.09, -0.07, -0.03, -0.11, -0.11, -0.17, -0.07, 0.01, 0.08, -0.13, -0.14, -0.19, 0.05, 0.06, 0.03, -0.02, 0.06, 0.04, 0.05, -0.2, -0.11, -0.06, -0.02, -0.08, 0.05, 0.02, -0.08, 0.01, 0.16, -0.07, -0.01, -0.1, 0.18, 0.07, 0.16, 0.26, 0.32, 0.14, 0.31, 0.15, 0.11, 0.18, 0.32, 0.38, 0.27, 0.45, 0.4, 0.22, 0.23, 0.32, 0.45, 0.33, 0.47, 0.61, 0.39, 0.39, 0.54, 0.63, 0.62, 0.54, 0.68, 0.64, 0.66, 0.54, 0.66, 0.72, 0.61, 0.64, 0.68, 0.75, 0.9, 1.02, 0.92, 0.85, 0.98, 0.903592857, 0.949092857, 0.955792857, 0.997892857, 1.048392857, 1.068092857, 1.104792857, 1.122192857, 1.125792857, 1.156292857, 1.160992857, 1.201692857, 1.234692857, 1.255392857, 1.274392857, 1.283792857, 1.319992857, 1.369992857, 1.385592857, 1.380892857, 1.415092857, 1.439892857, 1.457092857, 1.493592857, 1.520292857, 1.517692857, 1.538092857, 1.577192857, 1.575492857, 1.620392857, 1.657092857, 1.673492857, 1.669992857, 1.706292857, 1.707892857, 1.758592857, 1.739492857, 1.740192857, 1.797792857, 1.839292857, 1.865392857, 1.857692857, 1.864092857, 1.881192857, 1.907592857, 1.918492857, 1.933992857, 1.929392857, 1.931192857, 1.942492857, 1.985592857, 1.997392857, 2.000992857, 2.028692857, 2.016192857, 2.020792857, 2.032892857, 2.057492857, 2.092092857, 2.106292857, 2.117492857, 2.123492857, 2.121092857, 2.096892857, 2.126892857, 2.131292857, 2.144892857, 2.124092857, 2.134492857, 2.171392857, 2.163692857, 2.144092857, 2.145092857, 2.128992857, 2.129992857, 2.169192857, 2.186492857, 2.181092857, 2.217592857, 2.210492857, 2.223692857]

    gmst[2, :] = [-0.16, -0.08, -0.1, -0.16, -0.28, -0.32, -0.3, -0.35, -0.16, -0.1, -0.35, -0.22, -0.27, -0.31, -0.3, -0.22, -0.11, -0.11, -0.26, -0.17, -0.08, -0.15, -0.28, -0.37, -0.47, -0.26, -0.22, -0.39, -0.43, -0.48, -0.43, -0.44, -0.36, -0.34, -0.15, -0.14, -0.36, -0.46, -0.29, -0.27, -0.27, -0.19, -0.28, -0.26, -0.27, -0.22, -0.1, -0.22, -0.2, -0.36, -0.16, -0.1, -0.16, -0.29, -0.13, -0.2, -0.15, -0.03, -0.01, -0.02, 0.13, 0.19, 0.07, 0.09, 0.2, 0.09, -0.07, -0.03, -0.11, -0.11, -0.17, -0.07, 0.01, 0.08, -0.13, -0.14, -0.19, 0.05, 0.06, 0.03, -0.02, 0.06, 0.04, 0.05, -0.2, -0.11, -0.06, -0.02, -0.08, 0.05, 0.02, -0.08, 0.01, 0.16, -0.07, -0.01, -0.1, 0.18, 0.07, 0.16, 0.26, 0.32, 0.14, 0.31, 0.15, 0.11, 0.18, 0.32, 0.38, 0.27, 0.45, 0.4, 0.22, 0.23, 0.32, 0.45, 0.33, 0.47, 0.61, 0.39, 0.39, 0.54, 0.63, 0.62, 0.54, 0.68, 0.64, 0.66, 0.54, 0.66, 0.72, 0.61, 0.64, 0.68, 0.75, 0.9, 1.02, 0.92, 0.85, 0.98, 0.885114286, 0.899814286, 0.919314286, 0.942414286, 0.957814286, 1.000414286, 1.023114286, 1.053414286, 1.090814286, 1.073014286, 1.058114286, 1.117514286, 1.123714286, 1.123814286, 1.177514286, 1.190814286, 1.187514286, 1.223514286, 1.261714286, 1.289014286, 1.276414286, 1.339114286, 1.365714286, 1.375314286, 1.402214286, 1.399914286, 1.437314286, 1.464914286, 1.479114286, 1.505514286, 1.509614286, 1.539814286, 1.558214286, 1.595014286, 1.637114286, 1.653414286, 1.636714286, 1.652214286, 1.701014286, 1.731114286, 1.759214286, 1.782114286, 1.811014286, 1.801714286, 1.823014286, 1.842914286, 1.913014286, 1.943114286, 1.977514286, 1.982014286, 2.007114286, 2.066314286, 2.079214286, 2.126014286, 2.147314286, 2.174914286, 2.184414286, 2.218514286, 2.261514286, 2.309614286, 2.328014286, 2.347014286, 2.369414286, 2.396614286, 2.452014286, 2.473314286, 2.486514286, 2.497914286, 2.518014286, 2.561814286, 2.613014286, 2.626814286, 2.585914286, 2.614614286, 2.644714286, 2.688414286, 2.688514286, 2.685314286, 2.724614286, 2.746214286, 2.773814286]

    gmst[3, :] = [-0.16, -0.08, -0.1, -0.16, -0.28, -0.32, -0.3, -0.35, -0.16, -0.1, -0.35, -0.22, -0.27, -0.31, -0.3, -0.22, -0.11, -0.11, -0.26, -0.17, -0.08, -0.15, -0.28, -0.37, -0.47, -0.26, -0.22, -0.39, -0.43, -0.48, -0.43, -0.44, -0.36, -0.34, -0.15, -0.14, -0.36, -0.46, -0.29, -0.27, -0.27, -0.19, -0.28, -0.26, -0.27, -0.22, -0.1, -0.22, -0.2, -0.36, -0.16, -0.1, -0.16, -0.29, -0.13, -0.2, -0.15, -0.03, -0.01, -0.02, 0.13, 0.19, 0.07, 0.09, 0.2, 0.09, -0.07, -0.03, -0.11, -0.11, -0.17, -0.07, 0.01, 0.08, -0.13, -0.14, -0.19, 0.05, 0.06, 0.03, -0.02, 0.06, 0.04, 0.05, -0.2, -0.11, -0.06, -0.02, -0.08, 0.05, 0.02, -0.08, 0.01, 0.16, -0.07, -0.01, -0.1, 0.18, 0.07, 0.16, 0.26, 0.32, 0.14, 0.31, 0.15, 0.11, 0.18, 0.32, 0.38, 0.27, 0.45, 0.4, 0.22, 0.23, 0.32, 0.45, 0.33, 0.47, 0.61, 0.39, 0.39, 0.54, 0.63, 0.62, 0.54, 0.68, 0.64, 0.66, 0.54, 0.66, 0.72, 0.61, 0.64, 0.68, 0.75, 0.9, 1.02, 0.92, 0.85, 0.98, 0.945764286, 1.011064286, 1.048564286, 1.049564286, 1.070264286, 1.126564286, 1.195464286, 1.215064286, 1.246964286, 1.272564286, 1.262464286, 1.293464286, 1.340864286, 1.391164286, 1.428764286, 1.452564286, 1.494164286, 1.520664286, 1.557164286, 1.633664286, 1.654264286, 1.693264286, 1.730264286, 1.795264286, 1.824264286, 1.823864286, 1.880664286, 1.952864286, 1.991764286, 1.994764286, 2.085764286, 2.105764286, 2.155064286, 2.227464286, 2.249964286, 2.313664286, 2.341464286, 2.394064286, 2.457364286, 2.484664286, 2.549564286, 2.605964286, 2.656864286, 2.707364286, 2.742964286, 2.789764286, 2.847664286, 2.903564286, 2.925064286, 2.962864286, 3.002664286, 3.069264286, 3.133364286, 3.174764286, 3.217764286, 3.256564286, 3.306864286, 3.375464286, 3.420264286, 3.476464286, 3.493864286, 3.552964286, 3.592364286, 3.630664286, 3.672464286, 3.734364286, 3.789764286, 3.838164286, 3.882264286, 3.936064286, 3.984064286, 4.055764286, 4.098964286, 4.122364286, 4.172064286, 4.225264286, 4.275064286, 4.339064286, 4.375864286, 4.408064286, 4.477764286]

    if verbose:
        print(f"   gmst: nrcps,ngmstyears={nrcps},{nyears}")

    return gmst


def nahu_define_k2020_zenodo_landfall_adj() -> np.ndarray:
    """Return multiplicative landfalling-hurricane rate adjustments, from Jewson (2023), the BAMS paper.

    Returns a (19, 2, 7) array. Index 0 (0-19) is the region as in the
    BAMS paper. Index 1 is mean (0) or sd (1); mean=1 is no change,
    sd=0 is no uncertainty. Index 2 is category, -1 through 5 (7
    categories on the SSHWS scale). Rate changes are considered
    log-normally distributed.
    """
    # raw zenodo data: 19 regions x (mean, sd) x 8 raw categories (0,1,2,3,4,5,0.5,1.5)
    temp = np.zeros((19, 2, 8))

    temp[0, 0, :] = [0.849463589, 0.968951003, 1.069121654, 1.133829647, 1.180551961, 1.243894414, 0.939870042, 1.060855147]
    temp[1, 0, :] = [0.936553043, 1.033644032, 1.093007962, 1.143752534, 1.199483617, 1.259372170, 1.012794483, 1.108924994]
    temp[2, 0, :] = [0.954337550, 1.028613623, 1.085982513, 1.132517184, 1.188009288, 1.252352355, 0.992063288, 1.105240502]
    temp[3, 0, :] = [0.888880731, 1.013107518, 1.077927775, 1.122386145, 1.187707969, 1.267106056, 0.944588037, 1.054013104]
    temp[4, 0, :] = [0.869395701, 0.927685012, 0.969927409, 1.002238705, 1.037991753, 1.077361026, 0.898204952, 0.941770161]
    temp[5, 0, :] = [0.901507140, 0.957189508, 0.999361408, 1.022811032, 1.045642994, 1.082040059, 0.926288115, 0.971540330]
    temp[6, 0, :] = [0.936060191, 0.974764213, 0.999281009, 1.013121851, 1.035421177, 1.082652194, 0.961100283, 0.992400399]
    temp[7, 0, :] = [0.870646055, 0.933306989, 0.979423771, 1.012170428, 1.046084741, 1.084816460, 0.937372893, 0.988597535]
    temp[8, 0, :] = [0.922387873, 0.973287167, 0.996395827, 1.012339153, 1.040330944, 1.080969976, 0.940214625, 0.977488742]
    temp[9, 0, :] = [0.865387488, 0.930488278, 0.974829839, 1.004883752, 1.036270674, 1.079363177, 0.931964481, 0.971593643]
    temp[10, 0, :] = [0.869178252, 0.930935938, 0.971182717, 1.003855418, 1.040858834, 1.081391278, 0.887483637, 0.943009972]
    temp[11, 0, :] = [1.043141416, 1.106593779, 1.202312060, 1.292097328, 1.392325259, 1.508185796, 1.106297774, 1.162436759]
    temp[12, 0, :] = [0.874534644, 1.051654502, 1.189978415, 1.313471160, 1.437226542, 1.506759353, 0.982705505, 1.151722475]
    temp[13, 0, :] = [0.952845500, 1.049875426, 1.107833733, 1.143514354, 1.189827852, 1.248953349, 0.993816556, 1.093968026]
    temp[14, 0, :] = [0.925842281, 1.030026277, 1.112243239, 1.154933566, 1.191601985, 1.249720051, 0.985067169, 1.103516946]
    temp[15, 0, :] = [0.793065196, 0.961515731, 1.047180056, 1.101780464, 1.168576978, 1.263952260, 0.923181478, 1.037807727]
    temp[16, 0, :] = [0.796583263, 0.934252943, 1.027212532, 1.089222143, 1.166470851, 1.264034208, 0.878256205, 1.044077027]
    temp[17, 0, :] = [0.815770765, 0.844512029, 0.860527710, 0.868533403, 0.879270030, 0.895243956, 0.827583892, 0.857510479]
    temp[18, 0, :] = [0.849724826, 0.989659083, 1.091842201, 1.146493873, 1.181314135, 1.241908915, 0.939986466, 1.062801484]

    temp[0, 1, :] = [0.136322354, 0.277765723, 0.399917694, 0.477322688, 0.533561663, 0.610934100, 0.242839330, 0.388213375]
    temp[1, 1, :] = [0.233466928, 0.351045655, 0.417989700, 0.478224987, 0.546374887, 0.617649862, 0.322543620, 0.437590788]
    temp[2, 1, :] = [0.260337393, 0.344262659, 0.411588021, 0.467966669, 0.535278921, 0.613211534, 0.301114925, 0.435285809]
    temp[3, 1, :] = [0.176814344, 0.327969045, 0.406162069, 0.459166648, 0.537803676, 0.634187361, 0.243088217, 0.376083501]
    temp[4, 1, :] = [0.107831342, 0.166718201, 0.209613836, 0.242851034, 0.278825155, 0.319130843, 0.136581467, 0.180843584]
    temp[5, 1, :] = [0.141426592, 0.198590649, 0.241785123, 0.265095578, 0.288626299, 0.326090240, 0.166526927, 0.213027050]
    temp[6, 1, :] = [0.172912198, 0.212652069, 0.236845599, 0.251008331, 0.273362331, 0.321515742, 0.197950117, 0.229815535]
    temp[7, 1, :] = [0.105873386, 0.169231859, 0.215852288, 0.248692003, 0.283049907, 0.321941758, 0.172918370, 0.224784435]
    temp[8, 1, :] = [0.160694699, 0.212478822, 0.236859842, 0.251121698, 0.279466993, 0.320920760, 0.178249154, 0.216550219]
    temp[9, 1, :] = [0.104354296, 0.170301642, 0.214679558, 0.245617553, 0.277484433, 0.321186942, 0.170924227, 0.211292457]
    temp[10, 1, :] = [0.106495480, 0.170827736, 0.211016359, 0.244365203, 0.282297451, 0.324459370, 0.125110444, 0.182599486]
    temp[11, 1, :] = [0.287899267, 0.343932014, 0.437187315, 0.522349701, 0.621321005, 0.734012197, 0.342830104, 0.396627207]
    temp[12, 1, :] = [0.122240106, 0.285185278, 0.417747833, 0.536667165, 0.659108358, 0.723306406, 0.219842675, 0.380892503]
    temp[13, 1, :] = [0.189805764, 0.315707649, 0.392803918, 0.439581775, 0.501199665, 0.579753539, 0.242345703, 0.373911019]
    temp[14, 1, :] = [0.150931516, 0.288562609, 0.396211020, 0.453710787, 0.502085492, 0.578813176, 0.228265634, 0.385144561]
    temp[15, 1, :] = [0.076855424, 0.220779435, 0.291290760, 0.337257812, 0.394554596, 0.476161418, 0.185305043, 0.283231148]
    temp[16, 1, :] = [0.081220896, 0.199262410, 0.278983841, 0.330897361, 0.397685905, 0.482113437, 0.149353800, 0.292111674]
    temp[17, 1, :] = [0.120449069, 0.183145052, 0.217849923, 0.235313313, 0.258422241, 0.293370607, 0.145944784, 0.211143497]
    temp[18, 1, :] = [0.127876505, 0.292788071, 0.415113052, 0.481489459, 0.522805802, 0.594500924, 0.233186566, 0.379681077]

    # the zenodo data is cat 0,1,2,3,4,5,0.5,1.5; copy into cat -1,0,1,2,3,4,5
    # (cat -1 doesn't exist in the zenodo data, so cat 0's values are reused for it)
    landfall = np.zeros((19, 2, 7))
    landfall[:, :, 1:7] = temp[:, :, 0:6]
    landfall[:, :, 0] = temp[:, :, 0]

    return landfall


def nahu_k2020_rates_interpolation(
    rcp: int,
    baseyear1: int,
    baseyear2: int,
    targetyear: int,
    k2020settings: str,
    frequnc: str,
    quantile: float,
    randomseed: int,
    gmst: np.ndarray,
    landfall: np.ndarray,
    test: bool = False,
    verbose: bool = False,
    reflectinputs: bool = False,
) -> dict:
    """Interpolate landfall rate adjustments in time, based on GMST change.

    Computes the mean GMST change between a baseline period
    (`baseyear1`-`baseyear2`) and `targetyear`, for the given `rcp`
    scenario (using `gmst`, from `nahu_define_gmst_scenarios`), then
    uses that change to interpolate `landfall`'s (from
    `nahu_define_k2020_zenodo_landfall_adj`) rate distributions via a
    log-normal location-scale transform.

    Returns a dict with `mn1` (mean rate adjustment by region/cat),
    `sd1` (sd of the rate adjustment by region/cat), and `gmstchange`.
    """
    if reflectinputs:
        print("you specified the following inputs:")
        print(f" rcp={rcp}")
        print(f" baseyear1={baseyear1}")
        print(f" baseyear2={baseyear2}")
        print(f" targetyear={targetyear}")
        print(f" k2020settings={k2020settings}")
        print(f" frequnc={frequnc}")
        print(f" quantile={quantile}")
        print(f" randomseed={randomseed}")

    if rcp not in (2, 4, 6, 8):
        raise ValueError("rcp not valid...must be 2, 4, 6, or 8.")
    if not (1880 <= baseyear1 <= 2025):
        raise ValueError("baseyear1 not valid...must be >1878 and <2026.")
    if not (1880 <= baseyear2 <= 2025):
        raise ValueError("baseyear2 not valid...must be >1878 and <2026.")
    if not (1880 <= targetyear <= 2099):
        raise ValueError("targetyear not valid...must be >1878 and <2100.")
    if k2020settings != "Linear and Landfall":
        raise ValueError("k2020settings not valid...must be 'Linear and Landfall'.")
    if frequnc not in ("Use distribution", "Use mean of distribution", "Use other quantile"):
        raise ValueError(
            "frequnc not valid...must be 'Use distribution', 'Use mean of distribution', "
            "or 'Use other quantile'."
        )
    if not (1 <= quantile <= 99.0):
        raise ValueError("quantile must be >=1 and <=99.9.")

    # mean GMST change between the baseline period and the target year
    ircp = rcp // 2 - 1  # rcp in R's 1-indexed ircp -> 0-indexed
    year0 = 1879
    baseyear1a = baseyear1 - year0
    baseyear2a = baseyear2 - year0
    targetyeara = targetyear - year0
    gmst1 = gmst[ircp, baseyear1a - 1:baseyear2a].mean()
    gmst2 = gmst[ircp, targetyeara - 1]
    gmstchange = gmst2 - gmst1

    if verbose:
        print(f"   resulting gmstchange={gmstchange}")

    # use the GMST change to interpolate the location/scale parameters
    mn0 = landfall[:, 0, :]
    sd0 = landfall[:, 1, :]

    loc0 = np.log(mn0 * mn0 / np.sqrt(sd0 * sd0 + mn0 * mn0))
    sca0 = np.sqrt(np.log(1 + sd0 * sd0 / (mn0 * mn0)))

    loc1 = loc0 * gmstchange / 2
    sca1 = sca0 * gmstchange / 2

    mn1 = np.exp(loc1 + 0.5 * sca1 * sca1)
    v1a = -1 + np.exp(sca1 * sca1)
    v1b = np.exp(2 * loc1 + sca1 * sca1)
    sd1 = np.sqrt(v1a * v1b)

    if frequnc == "Use mean of distribution":
        sd1 = 0 * sd1

    if frequnc == "Use other quantile":
        mn1 = np.exp(loc1 + sca1 * norm.ppf(0.01 * quantile))
        sd1 = 0 * sd1

    # override with fixed test values, for testing purposes
    if test:
        print("***overwriting with test rate changes***")
        mn1 = np.tile([0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5], (19, 1))
        sd1 = np.zeros((19, 7))

    return {"mn1": mn1, "sd1": sd1, "gmstchange": gmstchange}


def nahu_write_settings(
    ipfilename: str,
    settingsfilename: str,
    rcp: int,
    baseyear1: int,
    baseyear2: int,
    targetyear: int,
    k2020settings: str,
    frequnc: str,
    quantile: float,
    randomseed: int,
    manual: bool,
    manualadjustments: dict,
) -> None:
    """Write out the settings used for `nahu_ylt_surgery`, to a csv file."""
    mn_str = ",".join(str(v) for v in np.atleast_1d(manualadjustments["mn"]))
    sd_str = ",".join(str(v) for v in np.atleast_1d(manualadjustments["sd"]))

    rows = [
        "Your selections:",
        "1. Source of adjustments,\tK7",
        f"2. Input file, {ipfilename}",
        "3. Number of simulations, N/A",
        f"4. RCP, {rcp}",
        f"5. Historical baseline start year, {baseyear1}",
        f"6. Historical baseline end year, {baseyear2}",
        f"7. Target year, {targetyear}",
        f"8. K7 selection, {k2020settings}",
        "10. Secondary Uncertainty,N/A",
        f"11. Frequency uncertainty distribution, {frequnc}",
        f"11.1. Other quantile, {quantile}",
        "12. Units\tmph (direct method),N/A",
        f"13. Random seed, {randomseed}",
        "14. Simulation algorithm,N/A",
        f"15. Manual Rate adjustments, {manual}",
        "15. Manual Rate adjustments cat,-1,0,1,2,3,4,5",
        f"15. Manual Rate adjustments mean, {mn_str}",
        f"15. Manual Rate adjustments sd, {sd_str}",
        "16. YRAT output,N/A",
        "17. Loss region definition,N/A",
    ]

    with open(settingsfilename, "w") as f:
        f.write("\n".join(rows) + "\n")


_WHATREG_GROUPS = {
    1: ["TX", "LA", "MS", "AL"],
    2: ["FL"],
    3: ["GA", "SC", "NC", "VA"],
    4: ["MD", "DE", "RI", "MA", "ME", "NY", "NJ"],
    5: ["Mexico"],
    6: ["Panama", "Costa Rica", "Nicaragua", "Honduras", "El Salvador", "Gautemala", "Belize"],
}
_WHATREG_LOOKUP = {abbr: reg for reg, abbrs in _WHATREG_GROUPS.items() for abbr in abbrs}


def whatreg(rg):
    """Convert a US state or Central American country abbreviation into a NAHU region number (1-7).

    Region 7 is the default for anything not in regions 1-6. `rg` can
    be a single string or an array-like of strings.
    """
    if isinstance(rg, str):
        return _WHATREG_LOOKUP.get(rg, 7)
    return np.array([_WHATREG_LOOKUP.get(r, 7) for r in rg])


def nahu_ylt_surgery(
    type_of_analysis: str,
    ipfilename: str,
    settingsfilename: str,
    ylt_opfilename: str,
    results_opfilename: str,
    nyearsinylt: int,
    rcp: int,
    baseyear1: int,
    baseyear2: int,
    targetyear: int,
    k2020settings: str,
    frequnc: str,
    quantile: float,
    units: str,
    randomseed: int,
    manual: bool,
    manualadjustments: dict,
    mincat: int,
    maxcat: int,
    test: bool = False,
    verbose: bool = False,
) -> dict:
    """Apply a climate-change rate adjustment to a hurricane YLT, end to end.

    Reads a longylt from `ipfilename` (needs `year`, `loss`, `wspd`,
    `lflat`, `lflon` columns), classifies each event by category (from
    windspeed) and region (from lon/lat), computes rate adjustments
    (either `manualadjustments`, or interpolated from the K2020/BAMS
    climate scenarios for the given `rcp`/target year), and applies
    them via `yltsurgery_groups` (`type_of_analysis="groups"`) or
    `yltsurgery` (anything else). Writes the adjusted longylt to
    `ylt_opfilename`, and returns both the original and adjusted
    longylts.

    `results_opfilename` is accepted for signature parity with the
    original but currently unused, the R version's results-writing
    step is commented out there too.
    """
    rng = np.random.default_rng(randomseed)

    if verbose:
        print("1: write out the settings to a csv file")
    nahu_write_settings(
        ipfilename, settingsfilename, rcp, baseyear1, baseyear2, targetyear,
        k2020settings, frequnc, quantile, randomseed, manual, manualadjustments,
    )

    if verbose:
        print("2: read the input longylt")
    longylt1 = pd.read_csv(ipfilename)

    if verbose:
        print("3: input checks")
    input_checks(longylt1, ["year", "loss", "wspd", "lflat", "lflon"], "nahu_ylt_surgery_groups")

    if verbose:
        print("4: add cat as a new column in the ylt, based on wspd")
    longylt1 = ylt_add_cat_2_longylt(longylt1, units)

    if verbose:
        print("5: add region as a new column in the ylt, based on lflat,lflon")
    longylt1 = ylt_add_region_2_longylt(longylt1)

    if verbose:
        print("6: aae and aal for the input ylt:")
        ylt_diagnostics_aaeaal_printf(longylt1, nyearsinylt)

    if verbose:
        print("7: set up the gmst scenarios")
    gmst = nahu_define_gmst_scenarios(verbose)

    if verbose:
        print("8: set up the rate adjustments, from the zenodo files related to the BAMS paper")
    landfallmodel = nahu_define_k2020_zenodo_landfall_adj()

    if verbose:
        print("9: do the temporal interpolation based on inputs, gmst and zenodo rates")
    ratesbycatreg = nahu_k2020_rates_interpolation(
        rcp, baseyear1, baseyear2, targetyear,
        k2020settings, frequnc, quantile, randomseed,
        gmst, landfallmodel, test, verbose, reflectinputs=False,
    )

    if verbose:
        print("10: convert adjustments to adjustments by event")
    if manual:
        rate_adjustments_by_row = ylt_rate_adjustments_cat_2_row(longylt1, manualadjustments)
    else:
        # nahu_k2020_rates_interpolation returns {"mn1", "sd1", "gmstchange"}, but
        # ylt_rate_adjustments_catreg_2_row needs {"mn", "sd"} -- R's version relies
        # on `$` partial-matching "mn"/"sd" to "mn1"/"sd1", which Python dicts don't do
        ratesbycatreg_for_row = {"mn": ratesbycatreg["mn1"], "sd": ratesbycatreg["sd1"]}
        rate_adjustments_by_row = ylt_rate_adjustments_catreg_2_row(longylt1, ratesbycatreg_for_row)

    # each event's group is just its category, shifted so groups start at 1
    groups = longylt1["cat"].to_numpy() + 2

    if verbose:
        print("12: make the adjusted ylt using ylt surgery")
    columns2copy = ["wspd", "lflat", "lflon", "cat", "region"]
    if type_of_analysis == "groups":
        longylt2 = yltsurgery_groups(
            longylt1, rate_adjustments_by_row, groups, columns2copy=columns2copy, rng=rng
        )
    else:
        longylt2 = yltsurgery(
            longylt1, rate_adjustments_by_row, columns2copy=columns2copy, rng=rng
        )

    if verbose:
        print("14: nevents, aae and aal for the adjusted ylt:")
        ylt_diagnostics_aaeaal_printf(longylt2, nyearsinylt)

    if verbose:
        print("15: look at % changes in aae, aal")
        ylt_diagnostics_aaeaal_change_printf(longylt1, longylt2, nyearsinylt)

    if verbose:
        print("16: look at % changes in aae, aal by cat")
        ylt_diagnostics_aaeaal_by_cat_change_printf(longylt1, longylt2, mincat, maxcat)

    if verbose:
        print("17: write out the new longylt")
    longylt2.to_csv(ylt_opfilename, index=False)

    return {"longylt1": longylt1, "longylt2": longylt2}
