import io
import tkinter as tk
import warnings
from pathlib import Path
from tkinter import filedialog
from typing import Literal, Tuple

import numpy as np
import pandas as pd
from pyaxion.axis_reader.waveforms.spike_v1 import Spike_v1


def ask_for_raw(title="Select AxIS .raw file"):
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title=title,
        filetypes=[("RAW files", "*.raw"), ("All files", "*.*")]
    )
    if not file_path:
        raise ValueError("No file selected.")
    root.destroy()
    return Path(file_path)

def ask_for_spk(title="Select .spk file"):
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title=title,
        filetypes=[("Spike files", "*.spk"), ("All files", "*.*")]
    )
    if not file_path:
        raise ValueError("No file selected.")
    root.destroy()
    return Path(file_path)

def sort_electrodes(electrodes:np.ndarray[int]):
    col = electrodes // 10
    row = electrodes % 10
    sorted_indices = np.lexsort((row, col))
    return sorted_indices

row_ids = ["A", "B", "C", "D", "E", "F", "G", "H"]

def shape_to_electrode_ids(shape):
    """Generates an array of electrode IDs for a given shape of the data array."""
    rows = np.arange(shape[0])
    cols = np.arange(shape[1])
    el_rows = np.arange(shape[2])
    el_cols = np.arange(shape[3])
    grid = np.meshgrid(rows, cols, el_rows, el_cols, indexing='ij')
    electrode_ids = np.vectorize(index_to_electrode_id)(*grid)
    return electrode_ids.flatten()

def index_to_electrode_id(row, col, el_row, el_col):
    """Turns the (0 based) index defining an electrode into its corresponding ID.
    
    Args:
        row (int): The row index of the well.
        col (int): The column index of the well.
        el_row (int): The row index of the electrode within the well (0-3).
        el_col (int): The column index of the electrode within the well (0-3).
    
    Returns:
        str: The electrode ID in the format "A1 E11" for the first electrode in well A1."""
    return f"{row_ids[row]}{col+1} E{el_row+1}{el_col+1}"

def make_times_vectors(data_array:np.ndarray[Spike_v1]) -> Tuple[list[np.ndarray], np.ndarray[str]]:
    """Turns a 4D array of `Spike_v1` objects into a list of spike time arrays for each electrode
    in row major order (i.e. well A1 E11 E12 E13 ..., A2 ..., A3 ..., ..., B1 ...)
    
    Empty electrodes/ None values are represented by empty arrays.
    Args:
        data_array (np.ndarray[Spike_v1]): A 4D array of `Spike_v1` objects extracted by using
            `ReturnDimension.BYELECTRODE`.
    
    Returns:
        out (Tuple[list[np.ndarray], np.ndarray[str]]): A tuple containing a list of spike
            time arrays and a corresponding array of electrode IDs."""
    if data_array.ndim != 4:
        raise ValueError("Expected a 4D array of spikes extracted by using" \
        "ReturnDimension.BYELECTRODE, but got an array with shape: " + str(data_array.shape))
    times = []
    for spikes in data_array.flatten():
        if spikes is not None:
            times.append(np.array([spike.start for spike in spikes]))
        else:
            times.append(np.array([]))
    return times, shape_to_electrode_ids(data_array.shape)

def read_axion_spike_list(file_path):
    """Reads a .csv file to create spike time arrays for each electrode."""
    buffer = io.BytesIO()
    with open(file_path, "rb") as f:
        for line in f:
            if line.startswith(b"\r\n"):
                break
            buffer.write(line)
    buffer.seek(0)
    data = pd.read_csv(buffer)
    plate_type = data.iloc[
        np.argwhere(data.iloc[:100,0].str.casefold().str.contains("plate type"))[0,0],1]
    match plate_type.split(" ")[-1]:
        case "6":
            indices = [2,3,8,8]
        case "12":
            indices = [3,4,8,8]
        case "24":
            indices = [4,6,4,4]
        case "48":
            indices = [6,8,4,4]
        case "96":
            indices = [8,12,3,3]
            warnings.warn("Plate type 96 is not well supported and may lead to incorrect" \
            "electrode ID assignment. Please check the output carefully.")
        case _:
            raise ValueError(f"Unsupported plate type: {plate_type}")
    data = data[["Time (s)", "Electrode"]]
    data["Electrode"] = data["Electrode"].str.replace("_", " E")
    groups = data.groupby("Electrode")
    times = {electrode: data["Time (s)"][index].values
             for electrode, index in groups.indices.items()}
    el_ids = shape_to_electrode_ids(indices)
    for el_id in el_ids:
        times.setdefault(el_id, np.array([]))
    return list(times.values()), el_ids

def reorder_well_data(data:np.ndarray, wells:list[str], order_by:Literal["row", "col"] = "row"):
    """Reorders the data array according to the order of the wells in the provided list."""
    if order_by == "row":
        # Capital A start at 65 in unicode
        key = [(ord(well[0])-65)%8*100+int(well[1:]) for well in wells]
        order = np.argsort(key)
        return data[order], np.array(wells)[order]
    elif order_by == "col":
        key = [int(well[1:])*100+(ord(well[0])-65)%8 for well in wells]
        order = np.argsort(key)
        return data[order], np.array(wells)[order]