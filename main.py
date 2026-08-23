import control as ct
from bode_plot import bode_plot
from fit_tf import fit_tf

tf, params = fit_tf('openloop.xlsx', plot=False)
s = ct.TransferFunction.s
H= 2.754e+03 * (1 + s/2.884e+03) / (s * (1 + s/4.677e+04))
bode_plot(tf*H)

