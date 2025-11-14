# TypeNet n-graph benchmark

TypeNet-style implementation for keystroke-dynamics authentication using a Siamese LSTM trained with triplet loss. This repository contains preprocessing, training, and evaluation code for extracting timing-based n-graph features from keystroke sequences and benchmarking the resulting embeddings.

Key points
- Uses timing features extracted from keystroke sequences, including unigraph, digraph, and trigraph latencies (and extended n-graphs). These correspond to columns like `UD` (unigraph) and the digraph/trigraph timing columns produced by `preprocessing.py`.
- Model follows a Siamese / triplet-loss approach inspired by TypeNet (Siamese LSTMs producing 128-d embeddings).

References
- A. Acien et al., "TypeNet: Deep Learning Keystroke Biometrics" (TBIOM 2022). https://arxiv.org/abs/2101.05570
- V. Dhakal et al., "Observations on typing from 136 million keystrokes" (CHI 2018). https://userinterfaces.aalto.fi/136Mkeystrokes/