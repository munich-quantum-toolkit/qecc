# Analog Information Decoding

This submodule provides means to conduct decoding simulations for quantum CSS
codes with analog syndrome information as proposed in the corresponding paper
{cite:labelpar}`berent2023analog`. Proper integration and setup is a work in
progress. The main functionality is provided in the {code}`simulators` module,
which contains the main classes that can be used to conduct several types of
simulations:

- {code}`AtdSimulator`: Analog Tanner graph decoding.
- {code}`SingleShotSimulator`: Analog single-shot decoding with meta checks.
- {code}`QssSimulator`: Quasi-single-shot decoding.

Moreover, {code}`memory_experiment_v2` contains methods for analog overlapping
window decoding, in particular the {code}`decode_multiround` method.

## Results

The {code}`results` directory contains the results used in the paper
{cite:labelpar}`berent2023analog`.

## Codes

The parity-check matrices of the codes used in the paper
{cite:labelpar}`berent2023analog` can be found in the directory
{code}`src/mqt/qecc/codes/instances/lifted_product`. Three dimensional toric
codes can either be constructed with the hypergraph product construction or with
a library, e.g., panqec {cite:labelpar}`huang2023panceq`.

## Code construction

The {code}`code_construction` directory contains the code used to construct
higher-dimensional hypergraph product codes, utilizing the generator
{code}`src/mqt/qecc/codes/constructions/hypergraph_product_code.py`, and used
the {code}`compute_distances.sh` script to automatically compute bounds on the
distances of the constructed codes using the GAP library QDistRnd
{cite:labelpar}`pryadko2023qdistrnd`.

The standalone code construction scripts in {code}`scripts/` and
{code}`scripts/numerics/code_construct/` use {code}`bposd`, which requires ldpc
2. Run them with {code}`uv run --script` so that uv installs their dependencies
separately from MQT QECC.

## Utils

Here we present an overview of the functionality of the utils package.

### Data Utils

We have implemented several utility functions as part of this package that might
be of independent interest for decoding simulations and data analysis. These are
provided in the {code}`data_utils` module.

### Simulation Utils

This module contains functionality needed throughout different simulation types.

### Dependencies

The simulators use the BP+OSD decoder from ldpc 3
{cite:labelpar}`roffe2023ldpc`. MQT QECC does not implement the soft-syndrome
minimum-sum decoder of {cite:labelpar}`berent2023analog`. The simulators decode
analog syndromes with analog Tanner graph decoding. The
{code}`SingleShotSimulator` and the {code}`QssSimulator` use it if
{code}`analog_tg=True`.

{code}`BpParams` keeps the simulator defaults of parallel min-sum updates and 30
iterations. Setting {code}`max_bp_iter=0` allows one iteration per column of the
check matrix. OSD uses the log-likelihood ratios from the final iteration.
Individual corrections can differ from those of ldpc 2.

For serial updates, use {code}`schedule="serial"`. The {code}`serial_relative`
schedule and the adaptive min-sum scaling factor {code}`ms_scaling_factor=0` are
unavailable in ldpc 3. Use a fixed scaling factor between 0 (exclusive) and 1
(inclusive).
