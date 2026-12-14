"""Simulation experiments for testing the spike train similarity analysis on synthetic data."""
import numpy as np
from MEADrugResponse.plotting import spike_vector_plot
from MEADrugResponse.analysis import make_counts_vectors

def simulate(times, duration=900,factor=2):
    """Runs all simulation experiments on the given spike time vectors."""
    argmax = np.argmax([len(t) for t in times])
    simulate_split(times[argmax], duration=duration)
    simulate_overstimulation(times[argmax], factor = factor)

def simulate_split(times, duration=900):
    """Simulates the comparison of the same electrode before a non effective stimulation
    (i.e. a compound or stimulus that does nothing to the cells) by splitting the spike times
    into two halves."""
    split_time = duration / 2
    t_left = times[times < split_time]
    t_right = times[times >= split_time] - split_time
    c_left = make_counts_vectors(t_left, window=1, overlap=0.5, end=450)
    c_right = make_counts_vectors(t_right, window=1, overlap=0.5, end=450)
    spike_vector_plot(t_left, t_right, c_left, c_right)

def simulate_overstimulation(t_left, factor=2):
    """Simulates the comparison of the same electrode with a compound that overstimulates the cells,
    inducing a high fire rate in the beginning of the recording and then a refractory period with
    no spikes."""
    t_left = np.array(t_left)
    t_right = t_left/factor
    c_left = make_counts_vectors(t_left, window=1, overlap=0.5, end=900)
    c_right = make_counts_vectors(t_right, window=1, overlap=0.5, end=900)
    spike_vector_plot(t_left, t_right, c_left, c_right)
