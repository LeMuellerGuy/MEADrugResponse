"""Entry point for the analysis of spike train similarity.

This script first asks for a .spk (spike) file to load, then calculates the metrics and outputs
the results in an excel file.

The metrics calculated are:
    - Jensen-Shannon distance of sliding window spike count distributions."""
import pickle
import tkinter as tk
import warnings
from collections import defaultdict
from pathlib import Path
from tkinter import filedialog

import numpy as np
from matplotlib import pyplot as plt
from pyaxion.axis_reader import AxisFile, ReturnDimension
from pyaxion.axis_reader.plate_management.plate_types import PlateTypes
from pyaxion.axis_reader.waveforms.spike_v1 import Spike_v1
from scipy.signal import butter, sosfiltfilt

from MEADrugResponse.analysis import (average_by_well, jensen_shannon,
                                      make_counts_vectors)
from MEADrugResponse.injection_time import find_injection_time
from MEADrugResponse.output import store_well_results
from MEADrugResponse.plotting import (fire_rate_by_well, js_distance,
                                      normalized_compound_results,
                                      plot_all_figures, plot_waveforms)
from MEADrugResponse.utility import (ask_for_raw, ask_for_spk,
                                     read_axion_spike_list, reorder_well_data)

# two recording Plate 1
compounds_1 = {
    "A1": "Medium", "B1": "Medium", "C1": "Medium", "D1": "Medium", "E1": "Medium", "F1": "Medium",
    "A2": "DMSO", "B2": "DMSO", "C2": "DMSO", "D2": "DMSO", "E2": "DMSO", "F2": "DMSO",
    "A3": "EtOH", "B3": "EtOH", "C3": "EtOH", "D3": "EtOH", "E3": "EtOH", "F3": "EtOH",
    "A4": "1µM Capsaicin", "B4": "1µM Capsaicin", "C4": "1µM Capsaicin", "D4": "1µM Capsaicin",
        "E4": "1µM Capsaicin", "F4": "1µM Capsaicin",
    "A5": "10µM Capsaicin","B5": "10µM Capsaicin", "C5": "10µM Capsaicin", "D5": "10µM Capsaicin",
        "E5": "10µM Capsaicin", "F5": "10µM Capsaicin",
    "A6": "Menthol", "B6": "Menthol", "C6": "Menthol", "D6": "Menthol",
    "E6": "Menthol", "F6": "Menthol",
    "A7": "AITC", "B7": "AITC", "C7": "AITC", "D7": "AITC", "E7": "AITC", "F7": "AITC",
    "A8": "abATP", "B8": "abATP", "C8": "abATP", "D8": "abATP", "E8": "abATP", "F8": "abATP",
}
# single long recording from Plate 3 and Plate 4
compounds_2 = {
    "A1": "Medium", "B1": "Medium", "C1": "Medium", "D1": "Medium", "E1": "Medium", "F1": "Medium",
    "A2": "DMSO", "B2": "DMSO", "C2": "DMSO", "D2": "DMSO", "E2": "DMSO", "F2": "DMSO",
    "A3": "EtOH", "B3": "EtOH", "C3": "EtOH", "D3": "EtOH", "E3": "EtOH", "F3": "EtOH",
    "A4": "10µM Capsaicin", "B4": "10µM Capsaicin", "C4": "10µM Capsaicin", "D4": "10µM Capsaicin",
        "E4": "10µM Capsaicin", "F4": "10µM Capsaicin",
    "A5": "Menthol", "B5": "Menthol", "C5": "Menthol", "D5": "Menthol",
        "E5": "Menthol", "F5": "Menthol",
    "A6": "AITC", "B6": "AITC", "C6": "AITC", "D6": "AITC", "E6": "AITC", "F6": "AITC",
    "A7": "abATP", "B7": "abATP", "C7": "abATP", "D7": "abATP", "E7": "abATP", "F7": "abATP",
    "A8": "DMSO", "B8":"EtOH", "C8": "10µM Capsaicin", "D8": "Menthol", "E8": "AITC", "F8": "abATP",
}
# two recording setup for Plate 2
compounds_3 = {
    "A1": "Medium", "B1": "Medium", "C1": "Medium", "D1": "Medium", "E1": "Medium", "F1": "Medium",
    "A2": "DMSO", "B2": "DMSO", "C2": "DMSO", "D2": "DMSO", "E2": "DMSO", "F2": "DMSO",
    "A3": "EtOH", "B3": "EtOH", "C3": "EtOH", "D3": "EtOH", "E3": "EtOH", "F3": "EtOH",
    "A4": "10µM Capsaicin", "B4": "10µM Capsaicin", "C4": "10µM Capsaicin", "D4": "10µM Capsaicin",
        "E4": "10µM Capsaicin", "F4": "10µM Capsaicin",
    "A5": "Menthol", "B5": "Menthol", "C5": "Menthol", "D5": "Menthol",
        "E5": "Menthol", "F5": "Menthol",
    "A6": "AITC", "B6": "AITC", "C6": "AITC", "D6": "AITC", "E6": "AITC", "F6": "AITC",
    "A7": "abATP", "B7": "abATP", "C7": "abATP", "D7": "abATP", "E7": "abATP", "F7": "abATP",
    "A8": "1µM Capsaicin", "B8":"1µM Capsaicin", "C8": "1µM Capsaicin", "D8": "1µM Capsaicin",
        "E8": "1µM Capsaicin", "F8": "1µM Capsaicin",
}

def run_spike_list():
    """Asks for a .csv file containing an Axion spike list and plots the fire
    rate over time by well."""
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Select .csv file containing spike list",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    if not file_path:
        raise ValueError("No file selected.")
    root.destroy()
    file_path = Path(file_path)
    times, electrodes = read_axion_spike_list(file_path)
    counts, time_vector = make_counts_vectors(times, window=0.1, overlap=0.5, end=900)
    avgs, wells = average_by_well(counts, electrodes)
    avgs, wells = reorder_well_data(avgs, wells, order_by="col")
    fire_rate_by_well(wells, avgs, time_vector, exclude_all0=True)

def get_spike_window(spikes:np.ndarray[Spike_v1], well:str, offset:float, window_size:float):
    """Helper function to get spike times in a specific window around an injection time."""
    well_row = ord(well[0]) - 65
    well_col = int(well[1:]) - 1
    well_spk_data = spikes[well_row, well_col, ...].flatten(order="F")
    if not any(well_spk_data):
        return [np.array([]) for _ in range(len(well_spk_data))]
    well_times = [
        np.array([spike.start for spike in el_data]) if el_data is not None
        else np.array([]) for el_data in well_spk_data]
    start = max(offset, 0)
    stop = offset + window_size
    return [times[(times >= start) & (times < stop)] for times in well_times]

def analyze_firing_behaviour(pre_window=60, post_window=60):
    spk_path = ask_for_spk()
    raw_path = ask_for_raw()
    (raw_path.parent/"trace_plots").mkdir(exist_ok=True)
    js_distances_by_well = {}
    mean_firing_rates_by_well = {}
    with AxisFile(spk_path) as spk_file:
        with AxisFile(raw_path) as raw_file:
            spk_data = spk_file.spikes.load_data(dimension=ReturnDimension.BYELECTRODE)
            split_times = find_injection_time(raw_path, "A1", order="col", time_bin=60)
            for well, inj_time in split_times.items():
                well_times = get_spike_window(spk_data, well,
                                              offset=inj_time-pre_window,
                                              window_size=pre_window+post_window)
                start = max(inj_time - pre_window, 0)
                stop = inj_time + post_window

                js_distances = []
                mean_firing_rates = []

                for times in well_times:
                    pre_spikes = times[times < inj_time]
                    post_spikes = times[times >= inj_time+0.1]
                    mean_firing_rates.append(
                        (len(post_spikes)/post_window) / (len(pre_spikes)/pre_window)
                        if len(pre_spikes) > 0 else 1)
                    counts_1 = make_counts_vectors(pre_spikes, window=1,
                                                   overlap=0.5, start=start, end=inj_time)[0]
                    counts_2 = make_counts_vectors(post_spikes, window=1,
                                                   overlap=0.5, start=inj_time+0.1, end=stop)[0]
                    js_distances.append(jensen_shannon(counts_1, counts_2))
                print(f"Well {well}: JS distance = {np.round(js_distances,4)}")
                print(f"Well {well}: Mean Firing Rate ratio = {np.round(mean_firing_rates,4)}")
                js_distances_by_well[well] = js_distances
                mean_firing_rates_by_well[well] = mean_firing_rates
    fig, ax = js_distance(compounds_1, js_distances_by_well)
    ax.set_title("Jensen-Shannon distance by Compound")
    ax.set_ylabel("JS distance")
    fig.tight_layout()
    fig, ax = js_distance(compounds_1, mean_firing_rates_by_well)
    ax.set_title("Mean Firing Rate Ratio by Compound")
    ax.set_ylabel("Mean Firing Rate Ratio (post/pre)")
    fig.tight_layout()
    plt.show()

def firing_decay_single_rec(pre_window=120, post_window=120, post_offset=120):
    spk_path = ask_for_spk("Select .spk file containing injection data")
    raw_path = ask_for_raw("Select .raw file containing injection data")

    injection_offset = int(input("Enter the time (in seconds) after the injection when the effect is expected to start: "))
    split_times = find_injection_time(raw_path, "A1", order="col", time_bin=60,
                                      offset=injection_offset)
    if min(split_times.values()) < pre_window:
        raise ValueError("Pre-window is too long for the earliest injection time.")
    pre_offset = min(split_times.values())/2

    with AxisFile(spk_path) as spk_file:
        spk_data = spk_file.spikes.load_data(dimension=ReturnDimension.BYELECTRODE)
        fr_data = {}
        js_data = {}
        for well, inj_time in split_times.items():
            pre_times = get_spike_window(spk_data, well,
                                         offset=pre_offset,
                                         window_size=pre_window)
            post_times = get_spike_window(spk_data, well,
                                          offset=inj_time+post_offset,
                                          window_size=post_window)
            pre_counts = make_counts_vectors(pre_times, window=1, overlap=0.5,
                                             start=pre_offset, end=pre_offset+pre_window)[0]
            post_counts = make_counts_vectors(post_times, window=1, overlap=0.5,
                                              start=inj_time+post_offset,
                                              end=inj_time+post_offset+post_window)[0]
            js_data[well] = jensen_shannon(pre_counts, post_counts)
            fr_data[well] = (len(pre_times)/pre_window, len(post_times)/post_window)

    compound_num = input("Which compound map to use for plotting? (1, 2 or 3)")
    if compound_num in ["1", "2", "3"]:
        compound_map = globals()[f"compounds_{compound_num}"]
    else:
        raise ValueError("Invalid compound map number.")
    store_well_results(js_data, fr_data, compound_map,
                       raw_path.parent/f"{raw_path.name}_well_results.xlsx")
    with open(raw_path.parent/(raw_path.name+"_js_results.pkl"), "wb") as f:
        pickle.dump(js_data, f)
    with open(raw_path.parent/(raw_path.name+"_fr_results.pkl"), "wb") as f:
        pickle.dump(fr_data, f)


def firing_decay_two_rec(pre_window=120, post_window=120, post_offset=120):
    """This function takes a spk file that was recorded as a baseline without any injections
    as well as a raw file and an spk file that were recorded during the injection process.
    
    It then finds the injection time for each well, and extracts spikes from an offset window
    after the injection. The spike count distributions and mean firing rates after the injection
    are compoared to the baseline recording."""
    spk_path_pre = ask_for_spk(title="Select .spk file containing pre-injection data")
    spk_path_post = ask_for_spk(title="Select .spk file containing injection data")
    raw_path = ask_for_raw("Select .raw file containing injection data")
    (raw_path.parent/"decay_plots").mkdir(exist_ok=True)
    # collect spikes from the baseline recording
    pre_data = {}
    with AxisFile(spk_path_pre) as spk_pre:
        pre_offset = spk_pre.spikes.duration/2
        spk_data_pre = spk_pre.spikes.load_data(timespan=[pre_offset, pre_offset+pre_window],
                                                dimension=ReturnDimension.BYELECTRODE)
        for i in range(spk_data_pre.shape[0]):
            for j in range(spk_data_pre.shape[1]):
                key = f"{chr(65+i)}{j+1}"
                pre_times = get_spike_window(spk_data_pre, key,
                                         offset=pre_offset, window_size=pre_window)
                pre_counts = make_counts_vectors(pre_times, window=1, overlap=0.5,
                                                 start=pre_offset, end=pre_offset+pre_window)[0]
                fire_rate = np.array([len(times)/pre_window for times in pre_times])
                pre_data[key] = (fire_rate, pre_counts)
    post_data = {}
    with AxisFile(spk_path_post) as spk_post:
        split_times = find_injection_time(raw_path, "A1", order="col", time_bin=60)
        spk_data_post = spk_post.spikes.load_data(dimension=ReturnDimension.BYELECTRODE)
        for well, inj_time in split_times.items():
            # floating point errors can sometimes cause shape mismatches, so we enforce rounding
            start = np.round(max(inj_time+post_offset, 0),6)
            stop = np.round(start + post_window,6)
            post_times = get_spike_window(spk_data_post, well,
                                           offset=start,
                                           window_size=post_window)
            post_counts = make_counts_vectors(post_times, window=1, overlap=0.5,
                                              start=start,
                                              end=stop)[0]
            fire_rate = np.array([len(times)/post_window for times in post_times])
            post_data[well] = (fire_rate, post_counts)
    fr_data = {well: (pre_data[well][0], post_data[well][0]) for well in pre_data.keys()}
    js_data = {}
    for well in pre_data.keys(): #pylint: disable=consider-using-dict-items
        js_data[well] = jensen_shannon(pre_data[well][1], post_data[well][1])
    compound_num = input("Which compound map to use for plotting? (1, 2 or 3)")
    if compound_num in ["1", "2", "3"]:
        compound_map = globals()[f"compounds_{compound_num}"]
    else:
        raise ValueError("Invalid compound map number.")
    with open(raw_path.parent/(raw_path.name+"_js_results.pkl"), "wb") as f:
        pickle.dump(js_data, f)
    with open(raw_path.parent/(raw_path.name+"_fr_results.pkl"), "wb") as f:
        pickle.dump(fr_data, f)
    store_well_results(js_data, fr_data, compound_map,
                       raw_path.parent/f"{raw_path.name}_well_results.xlsx")
    fig, ax = js_distance(js_data, compound_map)
    ax.set_title("Jensen-Shannon distance by Compound")
    ax.set_ylabel("JS distance")
    fig.tight_layout()
    plt.show()
    fig, ax = normalized_compound_results(fr_data, compound_map)
    ax.set_title("Mean Firing Rate Ratio by Compound")
    ax.set_ylabel("Mean Firing Rate")
    fig.tight_layout()
    plt.show()

def plot_traces(wells="C1", time_bin=60):
    raw_path = ask_for_raw()
    with AxisFile(raw_path) as raw_file:
        for i in range(2000,2500, time_bin):
            start = i
            stop = i + time_bin
            raw_data = raw_file.raw_voltage.load_data(
                wells=wells, timespan=[start, stop],
                dimension=ReturnDimension.BYELECTRODE)
            raw_data = raw_data.flatten(order="C")
            raw_data = raw_data[[el is not None for el in raw_data]]
            raw_data = raw_data.reshape(-1, 16)
            sos = butter(3, 200, fs=12500, output='sos')
            if len(raw_data) == 1:
                voltage_traces = np.array([el.get_voltage_vector() for el in raw_data[0]])
                voltage_traces = sosfiltfilt(sos, voltage_traces, axis=1)
            else:
                voltage_traces = np.array([sosfiltfilt(sos, [el.get_voltage_vector() for el in well], axis=0)
                                    for well in raw_data])
                voltage_traces = np.mean(voltage_traces, axis=1)
            time_vector = np.arange(voltage_traces.shape[1])/12500+start
            fig, ax = plot_waveforms(voltage_traces, time_vector=time_vector)
            plt.show()

def get_well_order(dataset, order="col", starting_well="A1"):
    n_rows, n_cols, *_ = PlateTypes.get_electrode_dimensions(dataset.channel_array.plate_type)
    if order == "col":
        wells = [f"{chr(row+65)}{col}" for col in range(1, n_cols+1) for row in range(n_rows)]
        enumerator = n_rows
        
    elif order == "row":
        wells = [f"{chr(row+65)}{col}" for row in range(n_rows) for col in range(1, n_cols+1)]
        enumerator = n_cols
    else:
        raise ValueError(f"Invalid order. Expected 'row' or 'col' got {order}.")
    if starting_well == wells[0]:
        return [wells[i:i+enumerator] for i in range(0, len(wells), enumerator)]
    elif starting_well == wells[-1]:
        wells.reverse()
        return [wells[i:i+enumerator] for i in range(0, len(wells), enumerator)]
    else:
        raise ValueError("Unclear pipetting scheme.")
    
def well_to_compound_data(js_data, fr_data, compound_map):
    compound_js = defaultdict(list)
    compound_fr = defaultdict(list)
    for well in js_data.keys(): #pylint: disable=consider-using-dict-items
        compound = compound_map[well]
        compound_js[compound].extend(js_data[well])
        if len(compound_fr[compound]) == 0:
            compound_fr[compound] = fr_data[well]
        else:
            compound_fr[compound] = np.concat((compound_fr[compound], fr_data[well]), axis=-1)
    return compound_js, compound_fr

def fixed_offset_two_file(pre_window=120, post_window=120, expected_injection_duration=7,
                          starting_well="A1", order="col"):
    """Analyzes the firing decay after injection using fixed offset windows, without
    trying to find the injection time from the raw data. The windows are taken from the back
    of the file in a staggered pattern.
    
    Args:
        pre_window (float): Duration of the pre-injection window in seconds.
        post_window (float): Duration of the post-injection window in seconds.
        expected_injection_duration (float): Expected duration of the injection in minutes.
        starting_well (str): The well to start the analysis from.
        order (str): The order in which to process the wells, either "row" or "col".
    
    Returns:
        dict[str, list[float]]: A dictionary mapping well IDs to their Jensen-Shannon distances.
        dict[str, tuple[np.ndarray[float], np.ndarray[float]]]: A dictionary mapping well IDs to
            their before/after firing rates.
    """
    spk_pre_path = ask_for_spk(title="Select .spk file containing pre-injection data")
    spk_post_path = ask_for_spk(title="Select .spk file containing injection data")
    pre_data = {}
    post_data = {}
    with AxisFile(spk_pre_path) as spk_pre:
        pre_offset = spk_pre.spikes.duration/2
        spk_data_pre = spk_pre.spikes.load_data(timespan=[pre_offset, pre_offset+pre_window],
                                                dimension=ReturnDimension.BYELECTRODE)
        for i in range(spk_data_pre.shape[0]):
            for j in range(spk_data_pre.shape[1]):
                key = f"{chr(65+i)}{j+1}"
                pre_times = get_spike_window(spk_data_pre, key,
                                         offset=pre_offset, window_size=pre_window)
                pre_counts = make_counts_vectors(pre_times, window=1, overlap=0.5,
                                                 start=pre_offset, end=pre_offset+pre_window)[0]
                fire_rate = np.array([len(times)/pre_window for times in pre_times])
                pre_data[key] = (fire_rate, pre_counts)
    
    with AxisFile(spk_post_path) as spk_post:
        wells = get_well_order(spk_post.spikes, order=order,starting_well=starting_well)
        offset_per_well = expected_injection_duration*60 / (len(wells[0])*len(wells))
        duration = np.round(spk_post.spikes.mapped_data[-1]["startingSample"]/12500, 0)
        offsets = [duration-i*offset_per_well-1 for i in range(len(wells)*len(wells[0]))]
        offsets = list(reversed(offsets))
        offsets = [offsets[i:i+len(wells[0])] for i in range(0, len(offsets), len(wells[0]))]
        spk_data_post = spk_post.spikes.load_data(dimension=ReturnDimension.BYELECTRODE)
        for group, group_offset in zip(wells, offsets):
            for well, offset in zip(group, group_offset):
                start = offset-post_window
                post_times = get_spike_window(spk_data_post, well,
                                              offset=start,
                                              window_size=post_window)
                post_counts = make_counts_vectors(post_times, window=1, overlap=0.5,
                                                  start=start, end=start+post_window)[0]
                fire_rate = np.array([len(times)/post_window for times in post_times])
                post_data[well] = (fire_rate, post_counts)
    fr_data = {well: (pre_data[well][0], post_data[well][0]) for well in pre_data.keys()}
    js_data = {}
    for well in pre_data.keys(): #pylint: disable=consider-using-dict-items
        js_data[well] = jensen_shannon(pre_data[well][1], post_data[well][1])
    compound_num = input("Which compound map to use for plotting? (1, 2 or 3)")
    if compound_num in ["1", "2", "3"]:
        compound_map = globals()[f"compounds_{compound_num}"]
    else:
        raise ValueError("Invalid compound map number.")
    with open(spk_post_path.parent/(spk_post_path.name+"_js_results.pkl"), "wb") as f:
        pickle.dump(js_data, f)
    with open(spk_post_path.parent/(spk_post_path.name+"_fr_results.pkl"), "wb") as f:
        pickle.dump(fr_data, f)
    store_well_results(js_data, fr_data, compound_map,
                       spk_post_path.parent/f"{spk_post_path.name}_well_results.xlsx")
    compound_js, compound_fr = well_to_compound_data(js_data, fr_data, compound_map)
    plot_all_figures(compound_js, compound_fr, None, spk_post_path,
                     js_threshold=1, fr_threshold=0.042)
    return compound_js, compound_fr

def fixed_offset_single_file(pre_window=120, post_window=120, expected_injection_duration=7,
                             injection_starting_time=1800, starting_well="A1", order="col"):
    """Analyzes the firing decay after injection using fixed offset windows, without
    trying to find the injection time from the raw data. The windows are taken from the back
    of the file in a staggered pattern.
    
    Args:
        pre_window (float): Duration of the pre-injection window in seconds.
        post_window (float): Duration of the post-injection window in seconds.
        expected_injection_duration (float): Expected duration of the injection in minutes.
        injection_starting_time (float): Time in seconds after the start of the recording when
            the injection is expected to start.
        starting_well (str): Well to start the staggered offset from. Either "A1" or "H12".
        order (str): Order in which the compounds were injected. Either "row" or "col".
    """
    spk_path = ask_for_spk(title="Select .spk file containing injection data")
    js_data = {}
    fr_data = defaultdict(list)
    with AxisFile(spk_path) as spk_post:
        wells = get_well_order(spk_post.spikes, order=order,starting_well=starting_well)
        offset_per_well = expected_injection_duration*60 / (len(wells[0])*len(wells))
        # calculate the offset from the back of the file

        duration = np.round(spk_post.spikes.mapped_data[-1]["startingSample"]/12500, 0)
        offsets = [duration-i*offset_per_well-1 for i in range(len(wells)*len(wells[0]))]
        offsets = list(reversed(offsets))
        # group in the same manner as the wells so we can zip
        offsets = [offsets[i:i+len(wells[0])] for i in range(0, len(offsets), len(wells[0]))]
        pre_offset = min(injection_starting_time/2, injection_starting_time - pre_window)
        spk_data = spk_post.spikes.load_data(dimension=ReturnDimension.BYELECTRODE)
        for group, group_offset in zip(wells, offsets):
            for well, offset in zip(group, group_offset):
                pre_start = pre_offset
                post_start = offset - post_window
                pre_times = get_spike_window(spk_data, well,
                                             offset=pre_start, window_size=pre_window)
                post_times = get_spike_window(spk_data, well,
                                              offset=post_start, window_size=post_window)
                pre_counts = make_counts_vectors(pre_times, window=1, overlap=0.5,
                                                 start=pre_start, end=pre_start+pre_window)[0]
                post_counts = make_counts_vectors(post_times, window=1, overlap=0.5,
                                                  start=post_start, end=post_start+post_window)[0]
                js_data[well] = jensen_shannon(pre_counts, post_counts)
                fr_data[well] = (np.array([len(el)/pre_window for el in pre_times]),
                                      np.array([len(el)/post_window for el in post_times]))
    compound_num = input("Which compound map to use for plotting? (1, 2 or 3)")
    if compound_num in ["1", "2", "3"]:
        compound_map = globals()[f"compounds_{compound_num}"]
    else:
        raise ValueError("Invalid compound map number.")
    with open(spk_path.parent/(spk_path.name+"_js_results.pkl"), "wb") as f:
        pickle.dump(js_data, f)
    with open(spk_path.parent/(spk_path.name+"_fr_results.pkl"), "wb") as f:
        pickle.dump(fr_data, f)
    store_well_results(js_data, fr_data, compound_map,
                       spk_path.parent/f"{spk_path.name}_well_results.xlsx")
    compound_js, compound_fr = well_to_compound_data(js_data, fr_data, compound_map)
    plot_all_figures(compound_js, compound_fr, None, spk_path,
                     js_threshold=1, fr_threshold=0.042)
    return compound_js, compound_fr

def load_data_from_pickle():
    root = tk.Tk()
    root.withdraw()
    out_dir = filedialog.askdirectory(title="Select output directory to save results")
    root.destroy()
    out_dir = Path(out_dir)
    paths = list(out_dir.iterdir())
    js_path = next((p for p in paths if "js" in p.name and p.suffix == ".pkl"), None)
    fr_path = next((p for p in paths if "fr" in p.name and p.suffix == ".pkl"), None)
    id_path = next((p for p in paths if "id" in p.name and p.suffix == ".pkl"), None)
    if js_path is None or fr_path is None:
        raise ValueError("Could not find both js and fr pickle files in the selected directory.")
    with open(js_path, "rb") as f:
        js_data = pickle.load(f)
    with open(fr_path, "rb") as f:
        fr_data = pickle.load(f)
    with open(id_path, "rb") as f:
        ids = pickle.load(f)
    return out_dir, js_data, fr_data, ids


if __name__ == "__main__":
    # plots the firing rate over time by well from a spike file
    # run_spike_list()

    compiled_js = {}
    compiled_fr = {}
    compiled_ids = {}
    # This iteration requires that the datasets with two files are analyzed first,
    # followed by the datasets with a single file. Thus, the datasets are ordered
    # as Plate 1 and 2, which had separate files, and Plate 3 and 4 with a single file.
    for i in range(4):
        if i < 2:
            # one baseline file, one injection file
            js, fr = fixed_offset_two_file()
        else:
            # one file with baseline period and injection period
            js, fr = fixed_offset_single_file()
        if len(compiled_js) == 0:
            compiled_js = {k: np.array(v) for k, v in js.items()}
            compiled_fr = {k: np.array(v) for k, v in fr.items()}
            compiled_ids = {k: np.full(len(v), i) for k, v in js.items()}
        else:
            for key, v in js.items():
                compiled_js[key] = np.concat((compiled_js[key], v), axis=-1)
            for key, v in fr.items():
                compiled_fr[key] = np.concat((compiled_fr[key], v), axis=-1)
            for key, v in js.items():
                compiled_ids[key] = np.concat((compiled_ids[key], np.full(len(v), i)), axis=-1)
    root = tk.Tk()
    root.withdraw()
    out_dir = filedialog.askdirectory(title="Select output directory to save results")
    root.destroy()

    if not out_dir:
        raise ValueError("No output directory selected. Results will not be saved.")
    out_dir = Path(out_dir)
    with open(out_dir/"compiled_js_results.pkl", "wb") as f:
        pickle.dump(compiled_js, f)
    with open(out_dir/"compiled_fr_results.pkl", "wb") as f:
        pickle.dump(compiled_fr, f)
    with open(out_dir/"compiled_ids.pkl", "wb") as f:
        pickle.dump(compiled_ids, f)

    # order is Plate 1, Plate 2, Plate 3, Plate 4
    out_dir, compound_js, compound_fr, compound_ids = load_data_from_pickle()
    plot_all_figures(compound_js, compound_fr, compound_ids, out_dir/"pooled",
                     js_threshold=0, fr_threshold=0.042)
    plt.close("all")
