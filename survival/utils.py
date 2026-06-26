from lifelines import KaplanMeierFitter
import numpy as np

def discretize_time_by_duration_quantiles(t, e, n):
    """Discretize time by equidistant survival probabilities.

    Based on the distribution of the event times. Estimate the survival
    function using the Kaplan-Meier estimator and make a grid of equidistant
    estimates (corresponding to quantiles of the input times). The result is a
    grid with cuts determined by event density.

    Proposed in Kvamme and Borgan, 2019 (arXiv:1910.06724).

    Parameters
    ----------
    t: list
        Patient times in the dataset.
    e: list
        Patient events in the dataset.
    n: int
        Number of intervals.
    Returns
    -------
    Time interval cuts (as numpy array).
    """
    kmf = KaplanMeierFitter()
    kmf.fit(durations=t, event_observed=e)
    km_estimates = kmf.survival_function_.values[:, 0]
    km_times = kmf.survival_function_.index.values
    s_cuts = np.linspace(km_estimates.min(), km_estimates.max(), n)
    cuts_idx = np.searchsorted(km_estimates[::-1], s_cuts)[::-1]
    cuts = km_times[::-1][cuts_idx]
    cuts = np.unique(cuts)
    cuts[0] = 0

    # Convert from years to days
    #cuts *= 365

    return cuts


def pad_sequences(sequences, max_len=None):
    lengths = [seq.shape[0] for seq in sequences]
    max_len = max_len or max(lengths)
    dim = sequences[0].shape[1]
    device = sequences[0].device

    padded = torch.zeros(len(sequences), max_len, dim, device=device)
    for i, seq in enumerate(sequences):
        padded[i, :lengths[i]] = seq

    return padded, lengths