import numpy as np

from ..tools import *


class Weak:
    """Simple 'weak learner' tests calibrated by sampling under the conditional null.

    statistic:
      'intercept'  : |sum_i (y_i - pi~_i)|. This is the score of an intercept. With a centred design and
                     no intercept in the model, the alternatives barely move it: it has (almost) no power.
                     Kept for reproducibility of the first version of the paper.
      'score-1'    : |x_j^T (Y - pi~)| with j = M[jpos]. Two-sided version of the Neyman-Pearson test of
                     theta0 against theta0 + nu e_j in the conditional exponential family.
      'score-max'  : max_j |x_j^T (Y - pi~)| / sqrt(G~_jj).
      'score-unweighted' : ||X_M^T (Y - pi~)||^2.
    See Battery.battery_pvalues for the full set of methods.
    """

    def __init__(self):
        pass

    def pval_weak_learner(self, statesnull, statesalt, barpi=None, signull=None, statistic='intercept', jpos=0,
                          rng=None):
        name = {'SIGLE-sat-1': 'SIGLE-sat-1', 'score-max': 'Score-max',
                'score-unweighted': 'Score-unweighted'}[statistic]
        statesnull = np.asarray(statesnull, dtype=float)
        if self.sampling_algorithm == 'SA':
            w = normalized_weights(log_proba(statesnull, signull))
            inc = False
        else:
            w, inc = None, True
        res = self.battery_pvalues(statesalt, statesnull, w, Y_cal=statesnull, w_cal=w, cal_include_obs=inc,
                                   methods=[name], jpos=jpos)
        return res[name].tolist()
