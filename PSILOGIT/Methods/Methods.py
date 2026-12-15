import numpy as np
import matplotlib.pyplot as plt

from ..tools import *
from .Battery import Battery
from .Sigle import Sigle
from .Taylor import Taylor
from .Weak import Weak


class Methods(Battery, Sigle, Weak, Taylor):

    def __init__(self):
        pass

    def _state_weights(self, states, sigalt):
        """Weights of states for an expectation under P_sigalt(.|E_M):
        uniform if the states are i.i.d. conditional draws (RS), P_sigalt(y) otherwise (SA / enumeration)."""
        if self.sampling_algorithm == 'RS' or states is None:
            return None
        return normalized_weights(log_proba(states, sigalt))

    def compute_power(self, lists_pvalues, names, alpha=0.05, states=None, sigalt=None):
        """Conditional power P_alt(p <= alpha | E_M) of each method.

        Fixed: the previous version divided the whole vector by the normalizing constant inside the loop
        over methods, so every method but the last one had power ~ 0, and it used compute_proba, which
        overflows for large N.
        """
        assert len(lists_pvalues) == len(names), 'You should provide exactly one name for each list of p-values'
        w = self._state_weights(states, sigalt)
        power = np.zeros(len(names))
        for j, pv in enumerate(lists_pvalues):
            rej = (np.asarray(pv) <= alpha).astype(float)
            power[j] = rej.mean() if w is None else w @ rej
        return power

    def plot_cdf_pvalues(self, lists_pvalues, names, states=None, sigalt=None, legend_outfig=False, figname=None,
                         ax=None):
        """CDF of the p-values (weighted by P_sigalt for SA/enumerated states). Draws on a new figure."""
        assert len(lists_pvalues) == len(names), 'You should provide exactly one name for each list of p-values'
        own = ax is None
        if own:
            fig, ax = plt.subplots(figsize=(5, 4.5))
        w = self._state_weights(states, sigalt)
        grid = np.linspace(0, 1, 201)
        for pv, name in zip(lists_pvalues, names):
            pv = np.asarray(pv)
            ww = np.full(len(pv), 1 / len(pv)) if w is None else w
            order = np.argsort(pv)
            cdf = np.concatenate([[0], np.cumsum(ww[order])])
            ax.step(grid, cdf[np.searchsorted(pv[order], grid, side='right')], where='post', label=name)
        ax.plot([0, 1], [0, 1], '--', color='grey', lw=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        if legend_outfig:
            ax.legend(fontsize=11, loc='upper center', bbox_to_anchor=(0.5, 1.01 + 0.13 * len(lists_pvalues)))
        else:
            ax.legend(fontsize=11)
        ax.set_title('CDF of the p-values', fontsize=13)
        if figname is not None:
            plt.savefig(f"{figname}.pdf", bbox_inches='tight')
            plt.savefig(f"{figname}.png", dpi=300, bbox_inches='tight')
        if own:
            plt.close(fig)
        return ax
