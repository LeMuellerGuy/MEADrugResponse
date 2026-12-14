"""Plots representative traces for each compound using the Plate 1 dataset."""

import matplotlib.pyplot as plt
import numpy as np

from pyaxion.axis_reader import AxisFile
from pyaxion.axis_reader.entries.channel_array import ChannelMapping

from MEADrugResponse.plotting import plot_waveforms, default_styling

candidates = [
    "F1E43",
    "D2E12",
    "E3E44",
    "F4E31",
    "C5E21",
    "D6E12",
    "A7E13",
    "D8E12",
]

compounds = {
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

injection_times = {
    "A3": 128.78,
    "A7": 326.64,
    "B5": 225.48,
    "B8": 363.69,
    "C4": 185.98,
    "C5": 228.48,
    "C8": 366.94,
    "D2": 98.59,
    "D6": 264.35,
    "D7": 336.08,
    "D8": 370.24,
    "E3": 141.50,
    "E8": 373.49,
    "F1": 58.21,
    "F3": 144.36,
    "F4": 195.24,
}

a = np.array([1, 2, 3], dtype=np.float32)
print(str(a.dtype))

time_window = np.array([-30, 30])

raw_file = "D:\\Substanzen\\Fib7_1\\20260317_Substances_III_application(000).raw"
spk_file = "D:\\Substanzen\\Fib7_1\\20260317_Substances_III_application(000).spk"

def qual_name(mapping:ChannelMapping):
    return f"{chr(mapping.well_row+65-1)}{mapping.well_column}"\
        f"E{mapping.electrode_column}{mapping.electrode_row}"

def candidates_to_mapping(mappings:list[ChannelMapping]):
    qual_names = [qual_name(mapping) for mapping in mappings]
    for candidate in reversed(candidates):
        index = qual_names.index(candidate)
        yield index, mappings[index]


if __name__ == "__main__":
    with AxisFile(raw_file) as rf:
        # with AxisFile()
        mappings = list(candidates_to_mapping(rf.raw_voltage.channel_array.channels))
        channel_idx = np.array([idx for idx, _ in mappings])
        mappings = [mapping for _, mapping in mappings]
        raw_traces = rf.raw_voltage.get_continuous_waveform(channel_idx, "all")
        time_slices = np.array(
            [injection_times[qual_name(mapping)[:2]] for mapping in mappings])[:, np.newaxis]\
                + time_window[np.newaxis, :]
        time_slices_idx = np.round(time_slices * rf.raw_voltage.sampling_frequency).astype(int)
        representative_traces = np.array([
            raw_traces[i].data[start:end]*raw_traces[i].source.voltage_scale
            for i, (start, end) in enumerate(time_slices_idx)
        ])
        representative_traces = np.clip(representative_traces, -50e-6, 35e-6)
        fig, ax = plot_waveforms(representative_traces, mappings,
                       np.linspace(time_window[0], time_window[1],
                                   len(representative_traces[0])), False)
        ax.set_yticklabels([compounds[label.get_text()[:2]]
                            for label in ax.get_yticklabels()],
                            rotation=45)
        for sp in ["left", "top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_linewidth(2)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("")
        ax.set_xlim(-30, 30)
        default_styling(fig, ax)
        ax.tick_params(axis="x", size=5, width=3)
        ax.tick_params(axis="y", length=0, pad=10)
        
        fig.tight_layout()
        plt.savefig("representative_traces.svg", dpi=300)
