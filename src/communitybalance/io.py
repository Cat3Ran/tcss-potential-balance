"""Input and output helpers shared by experiments and analysis tools.

Data-file standard, enforced by :func:`write_table`
---------------------------------------------------
* one file, one table: the first line is the header and every later line is a row;
* no titles, comments, blank separator rows, footers or prose cells;
* UTF-8 without BOM, LF line endings, minimal quoting;
* column order is fixed by the ``fields`` argument, never by dict iteration;
* missing values are empty fields, never ``--``, ``n/a`` or ``None``;
* booleans are 0/1 and floats are written with repr(), the shortest form
  that round-trips exactly;
* identifiers, parameters and provenance belong in ``*_metadata.json`` (machine
  fields only) or in the experiment README, never inside a table.
"""
import csv
import math
import pathlib

import numpy as np

_MISSING_TEXT = {"", "--", "---", "n/a", "na", "none", "nan", "null"}


def _cell(value):
    """Normalise one value to the standard table format."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "1" if value else "0"
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return ""
        return repr(number)          # shortest exact round-trip
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    text = str(value)
    return "" if text.strip().lower() in _MISSING_TEXT else text


def write_table(path, rows, fields):
    """Write dict ``rows`` as a standard data file and return the path."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(fields)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(fields)
        for row in rows:
            missing = [name for name in fields if name not in row]
            if missing:
                raise KeyError(f"{path.name}: rows lack fields {missing}")
            writer.writerow([_cell(row[name]) for name in fields])
    return path


def read_table(path):
    """Read a standard data file; empty cells come back as None."""
    with pathlib.Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return [
            {key: (None if value == "" else value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def load_adj_from_txt(filepath, pe_value=0.0):
    """Load a sign matrix and its edge-existence mask from a text file.

    ``pe`` entries are existing edges with an undetermined sign.  They are
    represented by ``pe_value`` in ``A`` and by ``True`` in the returned
    ``E_mask``.  A numeric zero in the input means that no edge exists.
    """
    rows_A = []
    rows_mask = []
    use_float = (pe_value != int(pe_value))
    dtype = float if use_float else int
    with open(filepath, "r") as handle:
        for line in handle:
            line = line.strip()
            if line == "":
                continue
            vals = line.split()
            row_A = []
            row_mask = []
            for value in vals:
                if value.lower() == "pe":
                    row_A.append(pe_value)
                    row_mask.append(True)
                else:
                    numeric = int(value)
                    row_A.append(numeric)
                    row_mask.append(numeric != 0)
            rows_A.append(row_A)
            rows_mask.append(row_mask)
    return np.array(rows_A, dtype=dtype), np.array(rows_mask, dtype=bool)
