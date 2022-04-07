""" had to add this to the fortran file:
Cf2py intent(out) rr
"""

for temperature in np.linspace(10,2000):
    for vv in range(0,3+1):
        for jj in range(0,80+1):

