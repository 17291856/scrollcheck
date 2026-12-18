"""scrollcheck - CPU-only audit of Vesuvius Challenge surface predictions.

Reads matched crops of a raw scroll volume and a published surface-prediction
volume straight from the public Vesuvius open-data bucket, computes a classical
multi-scale structure-tensor sheetness and normal field from the raw data, and
reports where the prediction and the volume's own laminar geometry disagree.

numpy is the only hard dependency; numcodecs is needed for blosc-compressed
arrays and matplotlib only for the optional figures.
"""

__version__ = "0.1.0"
