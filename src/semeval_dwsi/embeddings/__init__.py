"""
Vector cache and the xlm-roberta-large target encoder.

layers pools subwords. cache stores the resulting matrices. encoder runs
the frozen transformer. Importing this package does not import torch;
encoder.py does that when a script encodes text.
"""
