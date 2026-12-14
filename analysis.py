"""Analysis functions to estimate spike train similarity. Based on 
the Jensen-Shannon distance between spike count distributions."""
import numpy as np
from scipy.spatial.distance import jensenshannon

def make_counts_vectors(times:np.ndarray|list[np.ndarray], window=1, overlap=0.5, start=0, end=900):
    """Creates a vector of spike counts by sliding a window over the time axis and counting
    the spikes that fall in the window.

    Args:
        times (np.ndarray[float]): The spike time vector.
        window (int, optional): The window size in seconds. Defaults to 1.
        overlap (float, optional): The overlap percentage. Defaults to 0.5.
        start (int, optional): The start time of the recording. Defaults to 0.
        end (int, optional): The duration of the recording. Defaults to 900.

    Returns:
        np.ndarray[int]|list[np.ndarray[int]]: The number of spikes per window or a list thereof.
    """
    if isinstance(times, list):
        ret = [make_counts_vectors(t, window, overlap, start, end) for t in times]
        return np.array([r[0] for r in ret]), ret[0][1]
    bin_starts = np.linspace(start, end, int((end-start)/(window*(1-overlap))), endpoint=False)
    bin_ends = bin_starts + window
    last_index = np.searchsorted(times, bin_ends, side='right')
    first_index = np.searchsorted(times, bin_starts, side='left')
    time_vector = (bin_ends - bin_starts)/2 + bin_starts
    return  last_index - first_index, time_vector

def jensen_shannon(counts_1:np.ndarray[int]|list[np.ndarray[int]],
                   counts_2:np.ndarray[int]|list[np.ndarray[int]],
                   axis=1):
    """Calculates the Jensen-Shannon distance between two spike count distributions.

    Args:
        counts_1 (np.ndarray[int]|list[np.ndarray[int]]): The spike count vector(s) for the
            first condition.
        counts_2 (np.ndarray[int]|list[np.ndarray[int]]): The spike count vector(s) for the
            second condition.

    Returns:
        float|list[float]: The Jensen-Shannon distance(s) between the two distributions.
    """
    if isinstance(counts_1, list):
        return [jensen_shannon(c1, c2, axis=axis) for c1, c2 in zip(counts_1, counts_2)]
    if counts_1.ndim != counts_2.ndim:
        raise ValueError("Input arrays must have the same number of dimensions.")
    if counts_1.ndim == 1:
        counts_1 = counts_1.reshape(1, -1)
    if counts_2.ndim == 1:
        counts_2 = counts_2.reshape(1, -1)
    if counts_1.shape[1] < counts_2.shape[1]:
        counts_2 = counts_2[:, :counts_1.shape[1]]
    elif counts_2.shape[1] < counts_1.shape[1]:
        counts_1 = counts_1[:, -counts_2.shape[1]:]
    counts_1 = np.atleast_2d(counts_1)
    counts_2 = np.atleast_2d(counts_2)
    if axis == 0:
        counts_1 = counts_1.T
        counts_2 = counts_2.T
    p1 = np.array([np.histogram(counts_1[i], bins = np.arange(50), density=True)[0]
          for i in range(counts_1.shape[0])])
    p2 = np.array([np.histogram(counts_2[i], bins = np.arange(50), density=True)[0]
          for i in range(counts_2.shape[0])])
    # p1 = counts_1 / np.sum(counts_1, axis=axis, keepdims=True)
    # p2 = counts_2 / np.sum(counts_2, axis=axis, keepdims=True)
    out = jensenshannon(p1, p2, base=2, axis=axis)
    mask = np.isnan(out)
    # this happens if either of them is 0. We check whether they are zero both before and after
    # and assign similarity values accordingly.
    out[(np.sum(counts_1, axis=axis) == np.sum(counts_2, axis=axis)) & mask] = 1
    out[(np.sum(counts_1, axis=axis) != np.sum(counts_2, axis=axis)) & mask] = 0
    return out

def average_by_well(counts:list[np.ndarray[int]], el_ids:np.ndarray[str]):
    """Averages the spike counts by well by summing the counts of the electrodes in each well.

    Args:
        counts (list[np.ndarray[int]]): The list of spike count vectors for each electrode.
        el_ids (np.ndarray[str]): The corresponding array of electrode IDs.

    Returns:
        dict[str, np.ndarray[int]]: A dictionary mapping well IDs to their average spike count
            vectors."""
    wells = {}

    counts = np.array(counts)
    well_ids = np.array([el_id.split(" ")[0] for el_id in el_ids])
    counts = counts[np.argsort(well_ids)]
    wells, indices = np.unique(well_ids, return_index=True)
    avgs = [np.average(counts[indices[i]:indices[i+1]], axis=0) for i in range(len(wells)-1)]
    avgs.append(np.average(counts[indices[-1]:], axis=0))
    return np.array(avgs), wells

def filter_by_js(compound_js:dict, compound_fr:dict|None, compound_ids:dict|None, threshold=0):
    """Filters the compound dictionaries by the Jensen-Shannon distance values,
    keeping only the values above the threshold.
    
    Args:
        compound_js (dict): A dictionary mapping compound names to their Jensen-Shannon distance
            values.
        compound_fr (dict|None): A dictionary mapping compound names to their before/after
            firing rates.
        compound_ids (dict|None): A dictionary mapping compound names to their IDs.
            threshold (float): The threshold for filtering.
    Returns:
        out (dict, dict|None, dict|None): A tuple containing the filtered compound_js,
            compound_fr, and compound_ids dictionaries.
    """
    out_js = {}
    out_fr = {} if compound_fr is not None else None
    out_ids = {} if compound_ids is not None else None
    for compound, js in compound_js.items():
        mask = np.array(js) > threshold
        out_js[compound] = np.array(js)[mask]
        if out_fr is not None:
            out_fr[compound] = np.take_along_axis(compound_fr[compound],
                                                np.arange(mask.size)[mask][None,:],
                                                axis=1)
        if out_ids is not None:
            out_ids[compound] = np.array(compound_ids[compound])[mask]
    return out_js, out_fr, out_ids

def filter_by_fr(compound_fr:dict, compound_js:dict|None, compound_ids:dict|None, threshold=0.042):
    """Filters the compound dictionaries by the firing rate values, keeping only the values
    above the threshold.
    
    Args:
        compound_fr (dict): A dictionary mapping compound names to their before/after firing
            rates.
        compound_js (dict|None): A dictionary mapping compound names to their Jensen-Shannon
            distance values.
        compound_ids (dict|None): A dictionary mapping compound names to their IDs.
        threshold (float): The threshold for filtering.
    
    Returns:
        out (dict, dict|None, dict|None): A tuple containing the filtered compound_js,
            compound_fr, and compound_ids dictionaries."""
    out_js = {} if compound_js is not None else None
    out_fr = {}
    out_ids = {} if compound_ids is not None else None
    for compound, fr in compound_fr.items():
        mask = (fr[0,:] > threshold).flatten()
        if out_js is not None:
            out_js[compound] = np.array(compound_js[compound])[mask]
        out_fr[compound] = np.take_along_axis(fr,
                                              np.arange(mask.size)[mask][None,:],
                                              axis=1)
        if out_ids is not None:
            out_ids[compound] = np.array(compound_ids[compound])[mask]
    return out_js, out_fr, out_ids

def remove_outliers_fr(compound_fr:dict, compound_js:dict|None, compound_ids:dict|None, threshold=3):
    """Performs z-score based outlier removal removing anything outside (up and down) the threshold.
    
    Args:
        compound_fr (dict): A dictionary mapping compound names to their before/after firing
            rates.
        compound_js (dict|None): A dictionary mapping compound names to their Jensen-Shannon
            distance values.
        compound_ids (dict|None]: A dictionary mapping compound names to their IDs.
        threshold (float): The threshold for filtering.
    
    Returns:
        out (dict, dict|None, dict|None): A tuple containing the filtered compound_js,
            compound_fr, and compound_ids dictionaries."""
    out_js = {} if compound_js is not None else None
    out_fr = {}
    out_ids = {} if compound_ids is not None else None
    std = np.std(np.concat([fr[0] for fr in compound_fr.values()]))

    for compound, fr in compound_fr.items():
        fr = np.array(fr)
        z_scores = np.abs((fr - np.mean(fr, axis=1, keepdims=True)) / std)
        mask = np.all(z_scores < threshold, axis=0)
        if out_js is not None:
            out_js[compound] = np.array(compound_js[compound])[mask]
        out_fr[compound] = np.take_along_axis(fr,
                                              np.arange(mask.size)[mask][None,:],
                                              axis=1)
        if out_ids is not None:
            out_ids[compound] = np.array(compound_ids[compound])[mask]
    return out_js, out_fr, out_ids
