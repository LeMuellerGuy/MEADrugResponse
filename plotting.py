"""Functions to plot spike train similarity metrics."""
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pyaxion.axis_reader.plate_management.channel_mapping import ChannelMapping
from pyaxion.axis_reader.waveforms.spike_v1 import Spike_v1
from scipy.stats import false_discovery_control, mannwhitneyu

from MEADrugResponse.analysis import filter_by_fr, remove_outliers_fr, filter_by_js, jensen_shannon

statistics_pairings = [
    ("DMSO", "1µM Capsaicin"),
    ("DMSO", "10µM Capsaicin"),
    ("EtOH", "Menthol"),
    ("EtOH", "AITC"),
    ("EtOH", "abATP"),
]

def spike_vector_plot(times_1, times_2, counts_1, counts_2):
    """
    Plot spike times and their distributions for two different conditions/electrodes.
    This function creates a two-panel visualization:
    - Top panel: Scatter plot showing spike times for two conditions on separate horizontal lines
    - Bottom panel: Histograms comparing spike count distributions between the two conditions
    Parameters
    ----------
    times_1 : array-like
        Spike times (in seconds) for the first condition/electrode.
    times_2 : array-like
        Spike times (in seconds) for the second condition/electrode.
    counts_1 : array-like
        Spike counts per time window for the first condition/electrode.
    counts_2 : array-like
        Spike counts per time window for the second condition/electrode.
    Returns
    -------
    None
        Displays the plot using plt.show().
    Notes
    -----
    The Jensen-Shannon distance is calculated and displayed as the figure's main title,
    providing a measure of the similarity between the two spike count distributions.
    Spike times are plotted as vertical markers ('|') at y-positions 1.0 and 1.5 for
    the two conditions respectively.
    """

    fig, axs = plt.subplots(2, 1)
    axs[0].scatter(times_1, np.ones_like(times_1), marker='|')
    axs[0].scatter(times_2, np.ones_like(times_2) * 1.5, marker='|')
    axs[0].set_ylim(0.5, 2)
    axs[0].set_xlabel("Time (s)")
    axs[0].set_title("Spike Times")
    axs[0].set_ylabel("Electrode/Condition")
    axs[1].hist(counts_1, bins=np.arange(50), alpha=0.5, label='1')
    axs[1].hist(counts_2, bins=np.arange(50), alpha=0.5, label='2')
    axs[1].set_xlabel("Spike Count per Window")
    axs[1].set_ylabel("Frequency [-]")
    axs[1].legend()
    fig.suptitle("JS distance: " + str(jensen_shannon(counts_1[0], counts_2[0])))
    plt.show()

def fire_rate_by_well(wells:np.ndarray, rates:np.ndarray, x, exclude_all0=True):
    fig, ax = plt.subplots()
    if exclude_all0:
        mask = np.any(rates > 0, axis=1)
        wells = wells[mask]
        rates = rates[mask]
    # rates += 1e-10
    # rates = np.log10(rates)
    rates = (rates - rates.min()) / (rates.max() - rates.min())
    rates = np.clip(rates, 0, 0.1)
    rates = (rates - rates.min()) / (rates.max() - rates.min())
    for i, (well, rate) in enumerate(zip(wells, rates)):
        ax.plot(x, rate+i, label=well)
    ax.set_yticks(np.arange(len(wells)))
    ax.set_yticklabels(wells)
    ax.set_xlabel("Time [s]")
    plt.show()

def plot_waveforms(waveforms:np.ndarray, mapping:list[ChannelMapping]=None, time_vector=None,
                   average_wells=False):
    fig, ax = plt.subplots()
    if time_vector is None:
        time_vector = np.arange(waveforms.shape[1]) / 12500
    # well indices are always 1 based
    if mapping is not None:
        well_ids = [f"{chr(well.well_row+65-1)}{well.well_column}" for well in mapping]
        electrode_ids = [well.electrode_column*10+well.electrode_row for well in mapping]
    else:
        well_ids = [f"Well {i+1}" for i in range(waveforms.shape[0])]
        electrode_ids = ["1" for i in range(waveforms.shape[0])]
    if average_wells:
        unique_wells = np.unique(well_ids)
        averaged_waveforms = []
        for well in unique_wells:
            indices = [i for i, w in enumerate(well_ids) if w == well]
            averaged_waveforms.append(waveforms[indices].mean(axis=0))
        waveforms = np.array(averaged_waveforms)
        well_ids = unique_wells
        electrode_ids = ["avg"]*len(unique_wells)
    waveforms_normalized = (waveforms - waveforms.min()) / (waveforms.max() - waveforms.min())*0.8+0.15
    waveforms_normalized += np.arange(len(waveforms))[:, np.newaxis]
    medians = np.median(waveforms_normalized, axis=1)
    adjustment = np.arange(len(waveforms)) - medians
    waveforms_normalized += adjustment[:, np.newaxis]
    ax.plot(time_vector, waveforms_normalized.T, color="black",
            linewidth=0.5)
    # ax.set_ylim(-0.1, len(waveforms)+0.1)
    ax.set_yticks(np.arange(len(waveforms)))
    ax.set_yticklabels([f"{well_id} E{electrode_id}" for well_id,
                        electrode_id in zip(well_ids, electrode_ids)])
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Amplitude")
    return fig, ax

def plot_waveforms_with_spikes(waveforms:np.ndarray, spike_list:list[np.ndarray],
                               time_vector=None, mapping:list[ChannelMapping]=None):
    fig, ax = plot_waveforms(waveforms, mapping, time_vector)
    line_artists = list(ax.get_lines())
    for i, (spikes, line) in enumerate(zip(spike_list, line_artists)):
        c = line.get_color()
        ax.scatter(spikes, np.ones_like(spikes)*i, color=c, marker='|')
    return fig, ax

def plot_spike_raster(spikes:list[Spike_v1]):
    mapping = [spike.channel for spike in spikes]
    qual_names = np.array([f"{chr(channel.well_row+65-1)}{channel.well_column} "\
                  f"E{channel.electrode_column}{channel.electrode_row}"
                    for channel in mapping])
    unique = np.unique(qual_names)
    spike_map = {qual_name: spikes[qual_names == qual_name] for qual_name in unique}
    fig, ax = plt.subplots()
    for i, qual_name in enumerate(unique):
        spike_times = [spike.start for spike in spike_map[qual_name]]
        ax.scatter(spike_times, np.ones_like(spike_times)*i, marker='|')
    ax.set_yticks(np.arange(len(unique)))
    ax.set_yticklabels(unique)
    ax.set_xlabel("Time [s]")
    plt.show()

def mann_whitneyu_test(ax:plt.Axes, data:dict[str, list[float]], pairs:list[tuple[str, str]]):
    p_values = {}
    labels = list(data.keys())
    for control, compound in pairs:
        if control not in labels or compound not in labels:
            continue
        i1 = labels.index(control)
        i2 = labels.index(compound)
        d1 = data[control]
        d2 = data[compound]
        stat, p = mannwhitneyu(d1, d2, alternative="two-sided")
        p_values[(i1, i2)] = p
    # benjamini-hochberg correction for FDR
    ps = false_discovery_control(list(p_values.values()), method="bh")
    p_values = {k: (p, ps[i]) for i, (k, p) in enumerate(p_values.items())}
    for (compound, control), (p, p_corr) in p_values.items():
        print(f"{compound} vs {control}: U={stat}, p={p}, p_corrected={p_corr}")

    def add_sig_bar(ax:plt.Axes, x1, x2, y, h, p):
        if p < 0.001:
            text = "***"
        elif p < 0.01:
            text = "**"
        elif p < 0.05:
            text = "*"
        else:
            text = "n.s."

        ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=1.2, c='black')
        ax.text((x1+x2)/2, y+h, text, ha='center', va='bottom')

    # dynamic bar height
    y_max = max(np.max(v) for v in data.values())
    y_offset = (y_max - min(np.min(v) for v in data.values())) * 0.1
    h = y_offset * 0.3

    current_y = y_max + y_offset

    # only plot the significance for corrected p-values
    for (i,j), p_values in p_values.items():
        if p_values[1] < 0.05:
            add_sig_bar(ax, i, j, current_y, h, p_values[1])
            current_y += y_offset

def default_styling(fig:plt.Figure, ax:plt.Axes):
    font_size = 24
    fig.set_size_inches(10,12)

    # plt.rcParams.update({
    #     "font.size": font_size,
    #     "axes.titlesize": font_size,
    #     "axes.labelsize": font_size,
    #     "xtick.labelsize": font_size,
    #     "ytick.labelsize": font_size,
    #     "legend.fontsize": font_size,
    #     "figure.titlesize": font_size,
    # })

    ax.title.set_fontsize(font_size)
    ax.xaxis.label.set_size(font_size)
    ax.yaxis.label.set_size(font_size)
    ax.tick_params(axis="both", width=3, size=5, labelsize=font_size)

    legend = ax.get_legend()
    if legend is not None:
        for text in legend.get_texts():
            text.set_fontsize(font_size)
        legend.get_title().set_fontsize(font_size)

    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.set_fontsize(font_size)

    for text in fig.texts:
        text.set_fontsize(font_size)

    for spine in ax.spines.values():
        spine.set_linewidth(4)

    return fig, ax

def js_distance(compound_data:dict[str, list[float]], js_filtered=1):
    substance_data = defaultdict(list)
    for compound, values in compound_data.items():
        substance_data[compound].extend(np.nan_to_num(values, nan=1))
    compound_order = list(dict.fromkeys(compound_data.keys()))
    labels = [c for c in compound_order if len(substance_data[c]) > 0]
    data = [substance_data[c] for c in labels]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(12, 6))
    plots = ax.violinplot(data, positions=x, showextrema=False, showmedians=True)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlabel("Compound")
    ax.set_ylabel("Jensen-Shannon Distance (log2) [-]")
    # mann_whitneyu_test(ax, substance_data, statistics_pairings)
    if js_filtered < 1:
        fig.suptitle(f"Jensen-Shannon Distance by Compound\n(JSD > {js_filtered})")
    else:
        fig.suptitle("Jensen-Shannon Distance by Compound")
    after_color = "#000000"
    for patch in plots["bodies"]:
        patch.set_facecolor(after_color)
        patch.set_alpha(1)
    plots["cmedians"].set_color("#F58518")
    default_styling(fig, ax)
    fig.tight_layout()
    return fig, ax

def normalized_compound_results(compound_fr: dict[str, np.ndarray], fr_threshold=0.042,
                                js_filtered=1):
    """Plot normalized paired before/after values grouped by compound.
    """
    eps = 1/120
    _, compound_fr, _ = filter_by_fr(compound_fr, None, None, threshold=fr_threshold)
    _, compound_fr, _ = remove_outliers_fr(compound_fr, None, None, threshold=3)
    labels = [c for c, v in compound_fr.items() if v.size > 0]

    data = [compound_fr[c][1]/(compound_fr[c][0] + eps) for c in labels]

    x = np.arange(len(labels))
    # before_pos = x - 0.18
    # after_pos = x + 0.18

    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.2), 6))
    plots = ax.violinplot(
        data,
        positions=x,
        widths=0.3,
        showextrema=False,
        showmedians=True
    )

    after_color = "#000000"
    for patch in plots["bodies"]:
        patch.set_facecolor(after_color)
        patch.set_alpha(1)
    plots["cmedians"].set_color("#F58518")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlabel("Compound")
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylabel("Mean Firing Rate Ratio (post/pre) [-]")
    if js_filtered < 1:
        fig.suptitle(f"Normalized Mean Firing Rate by Compound\n(FR > {fr_threshold} Hz "
                     f"and JSD > {js_filtered})")
    else:
        fig.suptitle(f"Paired Mean Firing Rate by Compound\n(FR > {fr_threshold} Hz)")
    default_styling(fig, ax)
    fig.tight_layout()
    return fig, ax

def relative_change_compound_results(compound_fr: dict[str, np.ndarray], fr_threshold=0.042,
                                     js_filtered=1):
    """Plot normalized paired before/after values grouped by compound.
    """
    eps = 1/120
    _, compound_fr, _ = filter_by_fr(compound_fr, None, None, threshold=fr_threshold)
    _, compound_fr, _ = remove_outliers_fr(compound_fr, None, None, threshold=3)
    labels = [c for c, v in compound_fr.items() if v.size > 0]

    data = [(compound_fr[c][1]-compound_fr[c][0])/(compound_fr[c][0] + eps) for c in labels]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.2), 6))
    plots = ax.violinplot(
        data,
        positions=x,
        widths=0.3,
        showextrema=False,
        showmedians=True
    )

    after_color = "#000000"
    for patch in plots["bodies"]:
        patch.set_facecolor(after_color)
        patch.set_alpha(1)
    plots["cmedians"].set_color("#F58518")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    # ax.set_xlabel("Compound")
    ax.set_xlim(-0.6, len(labels) - 0.4)

    mann_whitneyu_test(ax, dict(zip(labels, data)), statistics_pairings)
    
    ax.set_ylabel("Relative Change ((post-pre)/pre) [-]")
    # if js_filtered < 1:
    #     fig.suptitle(f"Relative Change in Mean Firing Rate by Compound\n(FR > {fr_threshold} Hz "
    #                  f"and JSD > {js_filtered})")
    # else:
    #     fig.suptitle(f"Relative Change in Mean Firing Rate by Compound\n(FR > {fr_threshold} Hz)")
    default_styling(fig, ax)
    fig.tight_layout()
    return fig, ax

def compound_paired_boxplot(
    compound_fr: dict[str, tuple[np.ndarray, np.ndarray]],
    before_label: str = "Before",
    after_label: str = "After",
    fr_threshold=0.042,
    js_filtered=1
):
    """Plot paired before/after values grouped by compound.

    Args:
        compound_fr (dict[str, np.ndarray]):
            Mapping of compound names to a tuple containing (before_values, after_values).
            Each entry is reduced to a single datapoint via ``np.nanmean``.
        before_label (str, optional):
            Label for the before condition.
        after_label (str, optional):
            Label for the after condition.
        fr_threshold (float, optional):
            Threshold for filtering compounds based on their FR values.
        js_filtered (float, optional):
            Value indicating whether input data was filtered by JS distance. Only used
            for title annotation.
    """
    _, compound_fr, _ = filter_by_fr(compound_fr, None, None, threshold=fr_threshold)
    _, compound_fr, _ = remove_outliers_fr(compound_fr, None, None, threshold=3)
    labels = [c for c in compound_fr.keys() if compound_fr[c].size > 0]

    before_data = [compound_fr[c][0] for c in labels]
    after_data = [compound_fr[c][1] for i, c in enumerate(labels)]

    x = np.arange(len(labels))
    before_pos = x - 0.18
    after_pos = x + 0.18

    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.2), 6))
    before_box = ax.boxplot(
        before_data,
        positions=before_pos,
        widths=0.3,
        patch_artist=True,
        showfliers=False,
    )
    after_box = ax.boxplot(
        after_data,
        positions=after_pos,
        widths=0.3,
        patch_artist=True,
        showfliers=False,
    )

    before_color = "dimgray"
    after_color = "lightgray"
    for patch in before_box["boxes"]:
        patch.set_facecolor(before_color)
        patch.set(edgecolor="black")
    for patch in after_box["boxes"]:
        patch.set_facecolor(after_color)
        patch.set(edgecolor="black")


    rng = np.random.default_rng(42)
    for i, compound in enumerate(labels):
        pairs = compound_fr[compound]
        if pairs.size == 0:
            continue
        jitter = rng.uniform(-0.03, 0.03, size=pairs.shape[1])
        for j, (before_value, after_value) in enumerate(pairs.T):
            x_before = before_pos[i] + jitter[j]
            x_after = after_pos[i] + jitter[j]
            ax.plot(
                [x_before, x_after],
                [before_value, after_value],
                color="black",
                linewidth=0.7,
                zorder=2,
            )
            ax.scatter(x_before, before_value, s=20, color="black", marker="o", zorder=4)
            ax.scatter(x_after, after_value, s=20, color="black", marker="o", zorder=4)

    before_handle = plt.Line2D([], [], marker="o", linestyle="None", color=before_color,
                               label=before_label)
    after_handle = plt.Line2D([], [], marker="o", linestyle="None", color=after_color,
                              label=after_label)
    ax.legend(handles=[before_handle, after_handle], frameon=False)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    # ax.set_xlabel("Compound")
    ax.set_ylabel("Mean Firing Rate [Hz]")
    ax.set_xlim(-0.6, len(labels) - 0.4)
    # if js_filtered < 1:
    #     fig.suptitle(f"Paired Mean Firing Rate by Compound\n(FR > {fr_threshold} Hz "
    #                  f"and JSD > {js_filtered})")
    # else:
    #     fig.suptitle(f"Paired Mean Firing Rate by Compound\n(FR > {fr_threshold} Hz)")
    default_styling(fig, ax)
    fig.tight_layout()
    return fig, ax

def reactive_electrodes(compound_js, compound_fr, compound_ids, js_threshold=0, fr_threshold=0.042):
    fig, ax = plt.subplots(figsize=(8,6))
    keys = list(compound_js.keys())
    # we count the number of electrodes per dataset that pass the active electrode fr filter
    # compound_js, compound_fr, compound_ids = filter_by_fr(compound_fr, compound_js,
    #                                                       compound_ids, threshold=fr_threshold)
    # compound_js, compound_fr, compound_ids = remove_outliers_fr(compound_fr, compound_js,
    #                                                          compound_ids, threshold=3)
    # be aware that every element here is a list of two arrays
    fr_counts = {k: np.unique(compound_ids[k], return_counts=True) for k in keys}
    # we then filter by js and count again. Now we only need the counts since we already have
    # the ids of the datasets in the fr filtered counts
    compound_js, compound_fr, compound_ids = filter_by_js(compound_js, compound_fr,
                                                          compound_ids, threshold=js_threshold)
    js_counts = {k: np.unique(compound_ids[k], return_counts=True)[1] for k in keys}
    # we create a nan filled array of shape (n_compounds, n_datasets) and fill if we have data
    data = np.full((len(keys), max(len(fr_counts[k][0]) for k in keys)), np.nan)
    for i, k in enumerate(keys):
        for j, (id_, fr_count) in enumerate(zip(*fr_counts[k])):
            el = js_counts[k][j] / fr_count
            data[i, int(id_)] = el

    err = np.nanstd(data, axis=1)
    mean = np.nanmean(data, axis=1)
    markers = np.array(["o", "s", "D", "^"])
    ax.bar(np.arange(len(compound_js)), mean*100, yerr=err*100, capsize=5, color="grey")
    for i in range(data.shape[1]):
        ax.scatter(np.arange(len(compound_js)),
                   data[:, i]*100,
                   label=f"Dataset {i+1}", color="black", marker=markers[i % len(markers)])
    ax.set_xticks(np.arange(len(compound_js)))
    ax.set_xticklabels(keys, rotation=45, ha="right")
    ax.set_ylabel("Reactive Electrodes [%]")
    # fig.suptitle(f"Reactive Electrodes by Compound\n("
    #              f"JSD > {js_threshold})")
    default_styling(fig, ax)
    fig.tight_layout()
    return fig, ax

def plot_all_figures(compound_js:dict, compound_fr:dict, compound_ids:dict|None, spk_path:Path,
                     js_threshold=0, fr_threshold=0.042, show:bool=False):
    fig, ax = js_distance(compound_js)
    fig.savefig(spk_path.parent/f"{spk_path.name}_js_by_compound.svg", dpi=300)

    fig, ax = normalized_compound_results(compound_fr, fr_threshold=fr_threshold)
    fig.savefig(spk_path.parent/f"{spk_path.name}_fr_ratio_by_compound.svg", dpi=300)

    fig, ax = compound_paired_boxplot(compound_fr, fr_threshold=fr_threshold)
    fig.savefig(spk_path.parent/f"{spk_path.name}_fr_paired_by_compound.svg", dpi=300)

    fig, ax = relative_change_compound_results(compound_fr, fr_threshold=fr_threshold)
    fig.savefig(spk_path.parent/f"{spk_path.name}_fr_relative_change_by_compound.svg", dpi=300)

    if compound_ids is not None:
        fig, ax = reactive_electrodes(compound_js=compound_js, compound_fr=compound_fr,
                                      compound_ids=compound_ids, js_threshold=js_threshold,
                                      fr_threshold=fr_threshold)
        fig.savefig(spk_path.parent/f"{spk_path.name}_reactive_electrodes_by_compound.svg", dpi=300)

    compound_js_f, compound_fr_f, compound_ids = filter_by_js(compound_js, compound_fr,
                                                              compound_ids,
                                                              threshold=js_threshold)
    fig, ax = js_distance(compound_js_f, js_filtered=js_threshold)
    fig.savefig(spk_path.parent/f"{spk_path.name}_js_by_compound_filtered.svg", dpi=300)

    fig, ax = normalized_compound_results(compound_fr_f, fr_threshold=fr_threshold,
                                          js_filtered=js_threshold)
    fig.savefig(spk_path.parent/f"{spk_path.name}_fr_ratio_by_compound_filtered.svg", dpi=300)

    fig, ax = compound_paired_boxplot(compound_fr_f, fr_threshold=fr_threshold,
                                      js_filtered=js_threshold)
    fig.savefig(spk_path.parent/f"{spk_path.name}_fr_paired_by_compound_filtered.svg", dpi=300)

    fig, ax = relative_change_compound_results(compound_fr_f, fr_threshold=fr_threshold,
                                               js_filtered=js_threshold)
    fig.savefig(spk_path.parent/f"{spk_path.name}_fr_relative_change_by_compound_filtered.svg",
                dpi=300)
    if show:
        plt.show()
    plt.close("all")
