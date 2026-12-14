"""Finds the injection time for each well in a raw data file based on coincident artifacts.

Not used in the most recent version of the analysis."""
import pickle
import numpy as np
from pathlib import Path
from scipy.signal import find_peaks
from typing import Literal
import warnings
from pyaxion.axis_reader import AxisFile, ReturnDimension
from pyaxion.axis_reader.plate_management.plate_types import PlateTypes
from MEADrugResponse.utility import ask_for_raw
from MEADrugResponse.plotting import plot_waveforms
import matplotlib.pyplot as plt


def find_injection_time(file_path:Path = None, starting_well="A1",
                        order:Literal["row", "col"]="col", time_bin=60,
                        offset:float=0):
    """Asks for a raw data file to infer the injection time based on conicident artifacts."""
    if file_path is None:
        file_path = ask_for_raw()
    try:
        with open(file_path.parent/(file_path.name+"_injection_times.pkl"), "rb") as f:
            min_locs = pickle.load(f)
        print("Loaded injection times from file.")
        return min_locs
    except FileNotFoundError:
        print("No saved injection times found. Running detection algorithm.")
    def get_well_order(starting_well):
        nonlocal dset
        nonlocal order
        n_rows, n_cols, *_ = PlateTypes.get_electrode_dimensions(dset.channel_array.plate_type)
        if order == "col":
            wells = [f"{chr(row+65)}{col}" for col in range(1, n_cols+1) for row in range(n_rows)]
            return [wells[i:i+n_rows] for i in range(0, len(wells), n_rows)]
        if order == "row":
            wells = [f"{chr(row+65)}{col}" for row in range(n_rows) for col in range(1, n_cols+1)]
            return [wells[i:i+n_cols] for i in range(0, len(wells), n_cols)]
        raise ValueError(f"Invalid order. Expected 'row' or 'col' got {order}.")

    def find_agreeing_times(traces):
        n_traces, n_samples = traces.shape

        def linear_fit(locations):
            x = np.arange(locations.size, dtype=float)
            slope, intercept = np.polyfit(x, locations, 1)
            y_pred = slope * x + intercept
            ss_res = np.sum((locations - y_pred) ** 2)
            ss_tot = np.sum((locations - np.mean(locations)) ** 2)
            r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
            residuals = np.abs(locations - y_pred)
            return slope, intercept, r_squared, residuals, y_pred

        def extract_candidates(trace):
            mean = np.mean(trace)
            stdev = max(np.std(trace), 1e-9)
            all_peaks, _ = find_peaks(trace)
            if all_peaks.size == 0:
                return np.array([], dtype=int), np.array([], dtype=float)

            all_heights = trace[all_peaks]
            strong_peaks = all_peaks[all_heights >= (mean + 4 * stdev)]

            top_count = min(12, all_peaks.size)
            top_peaks = all_peaks[np.argsort(all_heights)[-top_count:]]
            global_peak = np.array([np.argmax(trace)], dtype=int)

            candidates = np.unique(np.concatenate([strong_peaks, top_peaks, global_peak]))
            strengths = (trace[candidates] - mean) / stdev
            return candidates.astype(int), strengths.astype(float)

        candidates = []
        strengths = []
        for trace in traces:
            cand, strength = extract_candidates(trace)
            candidates.append(cand)
            strengths.append(strength)

        # Fallback model from dominant peaks in each trace.
        fallback_times = np.argmax(traces, axis=1).astype(float)
        if fallback_times[0] > 0.5 * n_samples:
            raise ValueError("Time window likely too early.")
        if np.all(np.diff(fallback_times) > 0):
            slope0, intercept0, _, _, _ = linear_fit(fallback_times)
        else:
            slope0 = max(1.0, (fallback_times[-1] - fallback_times[0]) / max(1, n_traces - 1))
            intercept0 = fallback_times[0]

        tolerance = max(1000.0, 2.0 * abs(slope0), 0.02 * n_samples)
        missing_penalty = 3.0
        reversal_penalty = 10.0
        strength_weight = 2.8
        residual_weight = 0.6
        strong_spike_bonus = 0.8
        min_spacing_samples = 12500

        def evaluate_model(slope, intercept):
            chosen = np.zeros(n_traces, dtype=float)
            detected = np.zeros(n_traces, dtype=bool)
            score = 0.0

            for i in range(n_traces):
                pred = slope * i + intercept
                pred = float(np.clip(pred, 0, n_samples - 1))
                peak_idxs = candidates[i]

                if peak_idxs.size == 0:
                    chosen[i] = pred
                    score -= missing_penalty
                    if i > 0 and chosen[i] - chosen[i - 1] < min_spacing_samples:
                        return -np.inf, chosen, detected
                    continue

                residuals = np.abs(peak_idxs - pred)
                valid_mask = np.ones(peak_idxs.size, dtype=bool)
                if i > 0:
                    valid_mask = peak_idxs - chosen[i - 1] >= min_spacing_samples

                if np.any(valid_mask):
                    local_scores = strength_weight * strengths[i][valid_mask] - residual_weight * (
                        residuals[valid_mask] / (tolerance + 1.0)
                    )
                    valid_idxs = np.where(valid_mask)[0]
                    best_idx = int(valid_idxs[np.argmax(local_scores)])
                else:
                    chosen[i] = pred
                    score -= missing_penalty
                    if i > 0 and chosen[i] - chosen[i - 1] < min_spacing_samples:
                        return -np.inf, chosen, detected
                    continue

                best_peak = float(peak_idxs[best_idx])
                best_residual = float(residuals[best_idx])
                best_strength = float(strengths[i][best_idx])

                if best_residual <= tolerance:
                    chosen[i] = best_peak
                    detected[i] = True
                    score += (
                        strength_weight * best_strength
                        - residual_weight * best_residual / (tolerance + 1.0)
                        + strong_spike_bonus * max(0.0, best_strength - 6.0)
                    )
                else:
                    chosen[i] = pred
                    score -= missing_penalty

                if i > 0 and chosen[i] <= chosen[i - 1]:
                    score -= reversal_penalty + (chosen[i - 1] - chosen[i]) / (tolerance + 1.0)
                if i > 0 and chosen[i] - chosen[i - 1] < min_spacing_samples:
                    return -np.inf, chosen, detected

            return score, chosen, detected

        best_score = -np.inf
        best_times = slope0 * np.arange(n_traces, dtype=float) + intercept0
        best_detected = np.zeros(n_traces, dtype=bool)

        # Build candidate anchor traces for model hypotheses.
        anchor_traces = [i for i, cand in enumerate(candidates) if cand.size > 0]

        if len(anchor_traces) >= 2:
            for left_idx in range(len(anchor_traces) - 1):
                for right_idx in range(left_idx + 1, len(anchor_traces)):
                    i = anchor_traces[left_idx]
                    j = anchor_traces[right_idx]
                    for peak_i in candidates[i]:
                        for peak_j in candidates[j]:
                            if peak_j <= peak_i:
                                continue
                            slope = (peak_j - peak_i) / (j - i)
                            intercept = peak_i - slope * i
                            score, chosen, detected = evaluate_model(slope, intercept)
                            if score > best_score:
                                best_score = score
                                best_times = chosen
                                best_detected = detected

        # If no good anchored model exists, evaluate fallback trend.
        if not np.isfinite(best_score):
            best_score, best_times, best_detected = evaluate_model(slope0, intercept0)
        if not np.isfinite(best_score):
            raise ValueError("No valid event sequence with >=1s spacing in this time window.")

        # Refit trend using detected events and impute missing markers.
        detected_idxs = np.where(best_detected)[0]
        if detected_idxs.size >= 2:
            fit_slope, fit_intercept = np.polyfit(detected_idxs, best_times[detected_idxs], 1)
        else:
            fit_slope, fit_intercept = slope0, intercept0
        fit_pred = fit_slope * np.arange(n_traces, dtype=float) + fit_intercept
        fit_pred = np.clip(fit_pred, 0, n_samples - 1)

        min_locs = np.where(best_detected, best_times, fit_pred)
        min_locs = np.clip(np.round(min_locs), 0, n_samples - 1).astype(int)

        if np.any(np.diff(min_locs) <= 0):
            raise ValueError("No valid forward-moving event sequence in this time window.")
        spacing = np.diff(min_locs)
        if np.any(spacing < min_spacing_samples):
            raise ValueError("Events in this solution are closer than 1 second.")

        slope, intercept, r_squared, residuals, _ = linear_fit(min_locs.astype(float))
        print(f"Selected fit: y = {slope:.4f}x + {intercept:.4f}, R^2 = {r_squared:.4f}")
        if np.any(residuals > 2 * 12500):
            warnings.warn("Some traces deviate significantly from the selected trend.")
            if residuals[-1] > 2 * 12500:
                print("Shifting time window.")
                raise ValueError("Deviation likely due to wrong time window")

        # fig, ax = plot_waveforms(traces, average_wells=False)
        # for i, min_loc in enumerate(min_locs):
        #     marker_color = "red" if best_detected[i] else "orange"
        #     ax.scatter(min_loc/12500, i, color=marker_color, marker="|")
        # plt.show()
        return min_locs

    def average_well_traces(traces, mappings):
        well_dict = {}
        for trace, mapping in zip(traces, mappings):
            well_id = f"{chr(mapping.well_row+65-1)}{mapping.well_column}"
            if well_id not in well_dict:
                well_dict[well_id] = []
            well_dict[well_id].append(trace)
        return {well: np.mean(well_traces, axis=0) for well, well_traces in well_dict.items()}

    with AxisFile(file_path) as file:
        dset = file.raw_voltage
        wells = get_well_order(starting_well)
        t_offset = offset
        injection_times = {}
        for well in wells:
            well = ",".join(well)
            for t in range(int(t_offset), 900, 10):
                data = file.raw_voltage.load_data(wells = well,
                                                timespan=[t, t+time_bin],
                                                dimension=ReturnDimension.BYPLATE)
                traces = np.array([el.get_voltage_vector() for el in data])
                traces = average_well_traces(traces, [el.channel for el in data])
                print(traces.keys())
                traces = np.array([traces[well_] for well_ in well.split(",")])
                try:
                    found_times = find_agreeing_times(traces)/12500
                except ValueError:
                    continue
                for well_, inj_time in zip(well.split(","), found_times):
                    injection_times[well_] = inj_time+t
                t_offset = t+np.floor(np.max(found_times))
                time_vector = np.arange(traces.shape[1]) / 12500 + t
                fig, ax = plot_waveforms(traces, time_vector=time_vector)
                ax.scatter(found_times/12500+t, np.arange(len(traces)), color="red", marker="|")
                plt.show()
                break
                
        with open(file_path.parent/(file_path.name+"_injection_times.pkl"), "wb") as f:
            pickle.dump(injection_times, f)
        return injection_times
