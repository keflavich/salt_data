"""Build salt_freqs_corrected.ecsv: salt rotational rest frequencies corrected from the raw
ExoMol tables (*_rotational_transitions.ipac), following Ginsburg+2019
(miriam/analysis/salt_tables.py):

  * NaCl, Na37Cl: Cabezas+2016 (VizieR J/ApJ/825/150) calculated frequencies.
    Raw ExoMol (Barton) is low by ~1.3 (v0), 2.7 (v1), 4.3 (v2), 6.1 (v3) km/s near 230 GHz.
    CDMS agrees with Cabezas to <= 0.1 km/s.
  * KCl, K37Cl, 41KCl, 41K37Cl: CDMS where listed (v0/v1; 41K37Cl CDMS has v0-15). CDMS has no
    KCl/K37Cl/41KCl v>=2; SLAIM has v2 only
    to ~300-380 GHz, and Splatalogue line lists disagree by up to 0.3-0.9 km/s, so higher v
    use a v-ladder on the CDMS scale: offset(v,J) = offset(v-1,J) + step_v(J), with step_v
    from one list having both levels at that J (SLAIM v2-v1), else a linear-in-J fit to those
    steps; v>=3 (no catalog) takes step_v(J) from CDMS 41K37Cl (v0-15), whose v1/v2 steps match
    the other isotopologues' measured steps to ~0.1 km/s. (Constant second difference in v,
    which works for NaCl, drifts by up to 1.8 km/s at KCl v6 against CDMS 41K37Cl.) The 2019 global (v, J) poly2d
    errs by 1-2 km/s at v2 high J and v3, so it is only a last resort.
    Raw ExoMol is low by ~16.5 (v0), 18 (v1), 19 (v2), 19.5 (v3) km/s near 230 GHz.
  * AlCl, Al37Cl, AlF, NaF: ExoMol (Bernath) unchanged -- catalog offsets <= 0.6 km/s near 230 GHz,
    and the polynomial fit is unstable for these species.

Columns: species, vu, Ju, Jl, E_U [K], f_exomol [GHz], f_corr [GHz],
dv_kms (= c (f_corr - f_exomol) / f_corr), method.

Usage: python -I make_corrected_freqs.py [output.ecsv]
Default output: /orange/adamginsburg/salt/salt_data/salt_freqs_corrected.ecsv
"""
import sys
import numpy as np
import astropy.units as u
from astropy.table import Table, vstack
from astropy import modeling
from astroquery.splatalogue import Splatalogue
from astroquery.vizier import Vizier
import requests

SD = "/orange/adamginsburg/salt/salt_data/"
OUT = sys.argv[1] if len(sys.argv) > 1 else SD + "salt_freqs_corrected.ecsv"
C = 299792.458
FMIN, FMAX = 80.0, 1000.0
VMAX = 6   # NaCl v4-6 from Cabezas; KCl-family v>=3 via CDMS 41K37Cl step template
SPECIES = [("NaCl", "23Na-35Cl", " NaCl", "35"), ("Na37Cl", "23Na-37Cl", " Na37Cl", "37"),
           # 41K37Cl first: its CDMS entry (v0-15) is the v>=3 step template for the others
           ("41K37Cl", "41K-37Cl", "41K37Cl", None),
           ("KCl", "39K-35Cl", " KCl", None), ("K37Cl", "39K-37Cl", " K37Cl", None),
           ("41KCl", "41K-35Cl", "41KCl", None), ("AlCl", "27Al-35Cl", " AlCl", None),
           ("Al37Cl", "27Al-37Cl", " Al37Cl", None),
           ("AlF", "27Al-19F", " AlF", None), ("NaF", "23Na-19F", " NaF", None)]
KEEP_EXOMOL = {"AlCl", "Al37Cl", "AlF", "NaF"}
KCL_TEMPLATE_USERS = {"KCl", "K37Cl", "41KCl"}


def load_exomol(fn):
    t = Table.read(f"{SD}{fn}_rotational_transitions.ipac", format="ascii.ipac")
    m = (t["vu"] == t["vl"]) & (t["Ju"] - t["Jl"] == 1) & (t["vu"] <= VMAX) \
        & (t["Frequency"] > FMIN) & (t["Frequency"] < FMAX)
    t = t[m]
    # ExoMol tables can carry duplicate (v, J) rows; keep first
    _, idx = np.unique(np.array([t["vu"], t["Ju"]]).T, axis=0, return_index=True)
    return t[np.sort(idx)]


def cabezas():
    for srv in ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu"]:
        try:
            cats = Vizier(row_limit=-1, vizier_server=srv).get_catalogs("J/ApJ/825/150")
        except (requests.exceptions.HTTPError, requests.exceptions.ConnectionError):
            continue
        t = [c for c in cats if "nuCalc" in c.colnames][0]
        nu = np.array(t["nuCalc"], float)
        cm = np.array(t["x_nuCalc"]).astype(str) == "cm-1"
        nu[cm] = (nu[cm] * u.cm**-1).to(u.MHz, u.spectral()).value
        t["f"] = nu / 1e3
        t["Iso"] = np.array(t["Iso"]).astype(str)
        return t
    raise RuntimeError("VizieR unreachable for J/ApJ/825/150")


LIST_PRIORITY = ["CDMS", "SLAIM", "JPL"]


def catalog_by_list(ex, chem):
    """Associate Splatalogue lines with ExoMol (v, J) per line list.
    Returns {list: freq array aligned to ex (nan where absent)}, and a global poly2d
    offset model (catalog - ExoMol, GHz) used for association and as last resort."""
    t = Splatalogue.query_lines(FMIN * u.GHz, FMAX * u.GHz, chemical_name=chem,
                                energy_max=10000, energy_type="eu_k")
    fs = np.array(t["orderedfreq"], float) / 1e3
    ll = np.array(t["linelist"]).astype(str)
    exf = np.array(ex["Frequency"], float)
    vv_a, jj_a = np.array(ex["vu"], float), np.array(ex["Ju"], float)
    near = np.array([np.argmin(np.abs(exf - f)) for f in fs])
    d = fs - exf[near]
    ok = np.abs(C * d / fs) < 60   # reject mismatches before fitting
    model = modeling.fitting.LinearLSQFitter()(modeling.polynomial.Polynomial2D(2),
                                               vv_a[near[ok]], jj_a[near[ok]], d[ok])
    pred = exf + model(vv_a, jj_a)
    cat = {}
    for lst in np.unique(ll):
        fl = fs[ll == lst]
        arr = np.full(len(ex), np.nan)
        for i in range(len(ex)):
            dv = C * (fl - pred[i]) / fl
            j = np.argmin(np.abs(dv))
            if np.abs(dv[j]) < 40 and np.argmin(np.abs(pred - fl[j])) == i:
                arr[i] = fl[j]
        cat[lst] = arr
    return cat, model


def ladder_correct(ex, chem, template=None):
    """Offsets (km/s, catalog - ExoMol) on the CDMS scale.
    v0/v1: CDMS. Higher v (CDMS lacks v>=2): offset(v-1, J) + step_v(J), where step_v is
    taken from one line list that has both v and v-1 at that J (SLAIM for v2), else (v>=3)
    from `template` = {(v, J): step} measured in a sister isotopologue (CDMS 41K37Cl, v0-15),
    else from a linear-in-J fit to same-list steps; last resort step_v = 2 step_{v-1} -
    step_{v-2}. Returns f_corr, method, J-fits, and this species' CDMS steps {(v, J): step}."""
    cat, model = catalog_by_list(ex, chem)
    f_ex = np.array(ex["Frequency"], float)
    vu_a, ju_a = np.array(ex["vu"], int), np.array(ex["Ju"], int)
    key = {(v, J): i for i, (v, J) in enumerate(zip(vu_a, ju_a))}
    offl = {l: C * (a - f_ex) / a for l, a in cat.items()}
    lists = [l for l in LIST_PRIORITY if l in offl] + [l for l in offl if l not in LIST_PRIORITY]

    def pt(v, J, lst):
        a, b = key.get((v, J)), key.get((v - 1, J))
        if a is None or b is None:
            return np.nan
        return offl[lst][a] - offl[lst][b]

    fits = {}
    for v in range(1, VMAX + 1):
        jj, dd = [], []
        for J in np.unique(ju_a):
            for lst in lists:
                x = pt(v, J, lst)
                if np.isfinite(x):
                    jj.append(J); dd.append(x); break
        if len(jj) >= 3:
            fits[v] = np.polyfit(jj, dd, 1)

    tfit = {}
    if template:
        for v in sorted({k[0] for k in template}):
            jj = [J for (vv, J) in template if vv == v]
            if len(jj) >= 3:
                tfit[v] = np.polyfit(jj, [template[(v, J)] for J in jj], 1)

    def step(v, J):
        for lst in lists:
            x = pt(v, J, lst)
            if np.isfinite(x):
                return x, f"ladder_{lst}"
        if v >= 3 and template:
            if (v, J) in template:
                return template[(v, J)], "ladder_tmpl41K37Cl"
            if v in tfit:
                return np.polyval(tfit[v], J), "ladder_tmpl41K37Cl_Jfit"
        if v >= 2:
            for lst in lists:   # second difference from one list
                a, b = pt(v - 1, J, lst), pt(v - 2, J, lst)
                if np.isfinite(a) and np.isfinite(b):
                    return 2 * a - b, f"ladder_vquad_{lst}"
        if v in fits:
            return np.polyval(fits[v], J), "ladder_Jfit"
        if v >= 2:
            a, _ = step(v - 1, J)
            b, _ = step(v - 2, J) if v - 2 >= 1 else (np.nan, "")
            if np.isfinite(a) and np.isfinite(b):
                return 2 * a - b, "ladder_vquad_mixed"
        return np.nan, ""

    off = np.full(len(ex), np.nan)
    method = np.full(len(ex), "", dtype="U24")
    for v in range(VMAX + 1):
        for i in np.nonzero(vu_a == v)[0]:
            J = ju_a[i]
            if "CDMS" in offl and np.isfinite(offl["CDMS"][i]):
                off[i], method[i] = offl["CDMS"][i], "CDMS"
                continue
            b = key.get((v - 1, J))
            if v >= 1 and b is not None and np.isfinite(off[b]):
                sv, m = step(v, J)
                if np.isfinite(sv):
                    off[i], method[i] = off[b] + sv, m
                    continue
            for lst in lists:
                if np.isfinite(offl[lst][i]):
                    off[i], method[i] = offl[lst][i], lst
                    break
            else:
                fp = f_ex[i] + model(float(v), float(J))
                off[i], method[i] = C * (fp - f_ex[i]) / fp, "poly2d"
    f_corr = f_ex / (1 - off / C)
    cdms_steps = {}
    if "CDMS" in offl:
        for (v, J), i in key.items():
            b = key.get((v - 1, J))
            if v >= 1 and b is not None and np.isfinite(offl["CDMS"][i]) and np.isfinite(offl["CDMS"][b]):
                cdms_steps[(v, J)] = offl["CDMS"][i] - offl["CDMS"][b]
    return f_corr, method, fits, cdms_steps


rows = []
cab = None
kcl_template = None
for sp, fn, chem, iso in SPECIES:
    ex = load_exomol(fn)
    f_ex = np.array(ex["Frequency"], float)
    if iso is not None:
        if cab is None:
            cab = cabezas()
        c = cab[cab["Iso"] == iso]
        f_corr = np.full(len(ex), np.nan)
        for i, r in enumerate(ex):
            m = (c["V1"] == r["vu"]) & (c["V0"] == r["vl"]) & (c["J1"] == r["Ju"]) & (c["J0"] == r["Jl"])
            if m.any():
                f_corr[i] = c["f"][m][0]
        method = np.where(np.isfinite(f_corr), "Cabezas2016", "exomol_uncorrected").astype("U24")
        f_corr = np.where(np.isfinite(f_corr), f_corr, f_ex)
        print(f"{sp}: Cabezas match {np.sum(method == 'Cabezas2016')}/{len(ex)}")
    elif sp in KEEP_EXOMOL:
        f_corr = f_ex.copy()
        method = np.full(len(ex), "exomol", dtype="U24")
        print(f"{sp}: ExoMol kept")
    else:
        f_corr, method, fits, cdms_steps = ladder_correct(
            ex, chem, template=kcl_template if sp in KCL_TEMPLATE_USERS else None)
        if sp == "41K37Cl":
            kcl_template = cdms_steps
        print(f"{sp}: methods " + ", ".join(f"{m}:{np.sum(method == m)}" for m in np.unique(method))
              + " | step fits @J30: " + ", ".join(f"v{v} {np.polyval(p, 30):+.2f}" for v, p in fits.items()))
    t = Table(dict(species=[sp] * len(ex), vu=ex["vu"], Ju=ex["Ju"], Jl=ex["Jl"], E_U=ex["E_U"],
                   f_exomol=f_ex, f_corr=f_corr, dv_kms=C * (f_corr - f_ex) / f_corr, method=method))
    for v in range(VMAX + 1):
        s = t[(t["vu"] == v) & (t["f_corr"] > 200) & (t["f_corr"] < 500)]
        if len(s):
            meth = ",".join(f"{m}:{np.sum(s['method'] == m)}" for m in np.unique(s["method"]))
            print(f"   v={v} 200-500 GHz: dv {s['dv_kms'].min():+.2f}..{s['dv_kms'].max():+.2f} km/s  [{meth}]")
    rows.append(t)

out = vstack(rows)
# poly2d fallback only fires at the FMAX edge (v-1 partner above FMAX); it is off by ~12 km/s
# there, so drop those rows rather than ship wrong values
bad = out["method"] == "poly2d"
if bad.any():
    print("dropping poly2d-only rows:", list(zip(out["species"][bad], out["vu"][bad], out["Ju"][bad])))
    out = out[~bad]
out["E_U"].unit = u.K
out["f_exomol"].unit = u.GHz
out["f_corr"].unit = u.GHz
out["dv_kms"].unit = u.km / u.s
out.meta["comments"] = [l for l in __doc__.strip().splitlines()]
out.write(OUT, overwrite=True)
print("wrote", OUT, len(out), "rows")
