"""Provides classes to write results to disk, e.g. in excel files."""
from collections import defaultdict
import warnings
from pathlib import Path

import numpy as np
import openpyxl as px


class ExcelWriter:
    """Class managing the creation and writing of an excel file.
    
    Note:
        - All metrics must have the same plate type, which is determined by the
            first metric written.
        - If the specified file already exists, it will be overwritten without warning.
    
    Example usage:
    ```python
    writer = ExcelWriter(Path("results.xlsx"))
    writer.write_metric("JS distance", electrode_ids, js_values)
    writer.save()
    ```
    """
    def __init__(self, out_path:Path):
        if out_path.suffix != ".xlsx":
            out_path = out_path.with_suffix(".xlsx")
        if out_path.exists():
            warnings.warn(f"File {out_path} already exists and will be overwritten.")
        self.out_path = out_path
        self.workbook = px.Workbook()
        self.sheet = self.workbook.active
        self.metrics = {}
        self.plate_type = None

    @staticmethod
    def _id_plate_type(el_ids:list[str]):
        unique = np.unique(el_ids)
        rows = set(id_[0] for id_ in unique)
        # all other checks could be subslices of a 96 well plate, so we cannot check directly for
        # them
        if len(rows) > 6:
            return 96

        # cols = set(id_.split(" ")[0][1:] for id_ in unique)
        els = set(id_.split(" ")[1].strip("E") for id_ in unique)
        if len(unique) <= 384:
            if len(els) <= 16:
                return 24
            if len(els) > 16:
                return 6
        if len(unique) > 384:
            if len(els) <= 16:
                return 48
            if len(els) > 16:
                return 12
        raise ValueError("Could not determine plate type")

    def write_metric(self, name:str, el_ids:list[str], values:list[float]):
        """Writes a metric to the excel file. The metric is written in a new column
        with the name as header.

        Args:
            name (str): The name of the metric to write.
            el_ids (list[str]): The list of electrode IDs corresponding to the values.
            values (list[float]): The list of metric values to write."""
        if self.plate_type is None:
            self.plate_type = self._id_plate_type(el_ids)
        else:
            assert self.plate_type == self._id_plate_type(el_ids),\
                "All metrics must have the same plate type"
        self.metrics[name] = dict(zip(el_ids, values))

    def save(self):
        """Saves the excel file to the specified path."""
        if len(self.metrics) == 0:
            return
        el_ids = sorted(set(id_ for metric in self.metrics.values() for id_ in metric.keys()))
        for col, name in enumerate(self.metrics.keys(), start=2):
            self.sheet.cell(row=1, column=col, value=name)
        for row, el_id in enumerate(el_ids, start=2):
            self.sheet.cell(row=row, column=1, value=el_id)
            for col, metric in enumerate(self.metrics.values(), start=2):
                self.sheet.cell(row=row, column=col, value=metric.get(el_id, None))
        self.workbook.save(self.out_path)

def store_well_results(js_data, fr_data, compound_map, out_path):
    out_path = Path(out_path)
    substance_data_js = defaultdict(list)
    substance_wells_js = defaultdict(list)
    for well, js_values in js_data.items():
        substance = compound_map.get(well, "Unknown")
        substance_data_js[substance].append(np.nan_to_num(js_values, nan=1))
        substance_wells_js[substance].append(well)
    substance_data_fr = defaultdict(list)
    substance_wells_fr = defaultdict(list)
    for well, fr_values in fr_data.items():
        substance = compound_map.get(well, "Unknown")
        substance_data_fr[substance].append(fr_values)
        substance_wells_fr[substance].append(well)

    exl = px.Workbook()
    for compound in substance_data_js.keys(): #pylint: disable=consider-using-dict-items
        sheet = exl.create_sheet(compound)
        sheet.cell(row=2, column=1, value="Well/Electrode")
        format_sheet = True
        for i, well in enumerate(substance_wells_js[compound]):
            js_values = substance_data_js[compound][i]
            fr_values = substance_data_fr[compound][i]
            row = i + 3
            col = 2
            j = 0
            sheet.cell(row=row, column=1, value=well)
            if format_sheet:
                sheet.cell(row=1, column=col, value="Firing rate pre-injection")
            for j in range(len(fr_values[0])):
                sheet.cell(row=row, column=col+j, value=fr_values[0][j])
            if format_sheet:
                sheet.merge_cells(start_row=1, start_column=col, end_row=1, end_column=col+j)
                for k in range(col, col+j+1):
                    sheet.cell(row=2, column=k, value=k+1-col)
            col += j + 2
            if format_sheet:
                sheet.cell(row=1, column=col, value="Firing rate post-injection")
            for j in range(len(fr_values[1])):
                sheet.cell(row=row, column=col+j, value=fr_values[1][j])
            if format_sheet:
                sheet.merge_cells(start_row=1, start_column=col, end_row=1, end_column=col+j)
                for k in range(col, col+j+1):
                    sheet.cell(row=2, column=k, value=k+1-col)
            col += j + 2
            if format_sheet:
                sheet.cell(row=1, column=col, value="JS distance")
            for j, js_value in enumerate(js_values):
                sheet.cell(row=row, column=col+j, value=js_value)
            if format_sheet:
                sheet.merge_cells(start_row=1, start_column=col, end_row=1, end_column=col+j)
                for k in range(col, col+j+1):
                    sheet.cell(row=2, column=k, value=k+1-col)
            format_sheet = False
    exl.remove(exl["Sheet"])
    exl.save(out_path)
