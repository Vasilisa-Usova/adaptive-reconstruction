# Adaptive Reconstruction of Bosonic Qunatum States

A Python toolkit for reconstructing quantum states from measurement data using Bayesian inference, bootstrapped uncertainty estimation, and active learning via Boltzmann sampling. Designed for phase space representations of cat states using Wigner functions.

## Features

- **Bayesian Optimization**: Maximum a posteriori parameter estimation by incorporating inverse Wishart and Multivariante normal priors into physics-informed model
- **Bootstrapped Uncertainty**: Quantify reconstruction uncertainty through bootstrap resampling
- **Active Learning**: Boltzmann-weighted sampling to select optimal measurement points
- **Quantum Machines QUA Integration**: Lightweight framework for hardware control with simplified pulse sequence generation and mixed-parameter sweeping
- **Multi-backend Support**: Reconstruct states from simulated (QuTiP) or experimental (QM OPX) data

## Installation

### Requirements
- Python 3.11+
- NumPy, SciPy, Matplotlib, Plotly, Dash, qm-qua (for QM code), qutip (for qutip-simulated data)

### Setup

```bash
# Create environment
conda create -n myenv python=3.11
conda activate myenv

# Install dependencies
pip install numpy scipy matplotlib plotly dash h5py tqdm jupyter

# Optional: QuTiP for simulations
pip install qutip

# Optional: for QM measurements
pip install qm-qua, qualang-tools
```

### Example Notebooks

The repository provides ready-to-run notebooks in `example_notebooks/`:

- `Reconstruction with QuTip data.ipynb` – End-to-end reconstruction workflow using QuTiP-simulated data.
- `Reconstruction with QM OPX.ipynb` – End-to-end reconstruction workflow using measurements from Quantum Machines OPX hardware.
- `SimplifiedComplexSequences with QM OPX.ipynb` – Practical usage of `SimplifiedComplexSequences` for defining and running QM OPX pulse sequences.

## Web Dashboard (Dash)

The repository includes an interactive Dash app in `dashboard/app.py` for visualising reconstruction quality and convergence metrics.

### Start the app

Run from the repository root:

```bash
python -m dashboard.app
```

Then open:

```text
http://127.0.0.1:8062
```

### Input data format

The app expects a folder containing:

- `run0.json` (reconstruction data for one run)
- `fidelities_and_residuals.json` (postprocessed reconstruction metrics for 100 experimental runs)

Example folders are provided under `example_data/experiment_postprocessed/`, such as:

- `example_data/experiment_postprocessed/cat_3/`
- `example_data/experiment_postprocessed/cat_3_displaced/`
- `example_data/experiment_postprocessed/cat_3_rotated/`

### How to use

1. Enter or select the folder path in the input at the top of the page.
2. Click **Load**.
3. Inspect the generated plots:
    - reconstructed Wigner map,
    - measured points,
    - sigma-ratio quantile bands,
    - fidelity and residual evolution.

If the folder path is invalid or the expected JSON files are missing, the plot area remains hidden.

## Project Structure

```
core/
├── bayesian_mixture_model.py    # Cat state Wigner model and Bayesian model classes
├── bootstrapping.py              # Bootstrapped sampling and active learning
├── train_model.py                # Bayesian optimization training
├── parametrized_iw.py            # Inverse Wishart prior distributions
├── default_prior.py              # Default prior initialization
├── wigner_sampling.py            # Wigner function optimal sampling utilities - not part of the reconstruction

reconstruction/
├── base_reconstruction.py        # Base reconstruction class
├── qutip_reconstruction.py       # QuTiP integration
└── qm_reconstruction.py          # QM OPX integration

qm_measurements/
├── qm_driver.py                  # Lightweight Quantum Machines manager
├── sequence_experiment.py        # Experiment orchestration with mixed parameter sweeping
├── SimplifiedComplexSequences.py # Pulse sequence and QUA program generation
├── simplified_measurement_base.py # Base classes for QM measurements
├── hdf5.py                       # HDF5 file I/O for measurement data
└── simplified_data_handling.py   # Lightweight data structures (Parameter, Measurement, DataSet)

example_data/
├── all_pulses_292_cat_3.qu       # Sample QuTiP data file
├── qm_config.json                # Example of QM OPX configuration file
└── experiment_postprocessed/
    ├── cat_3                     # Experimental reconstruction data for the cat state
    ├── cat_3_displaced           # Experimental reconstruction data for the displaced cat state
    └── cat_3_rotated             # Experimental reconstruction data for the rotated cat state

example_notebooks/
├── Reconstruction with QuTip data.ipynb          # Reconstruction workflow with QuTiP-simulated data
├── Reconstruction with QM OPX.ipynb              # Reconstruction workflow with QM OPX hardware data
└── SimplifiedComplexSequences with QM OPX.ipynb  # `SimplifiedComplexSequences` usage with QM OPX

dashboard/
├── plotter_helpers.py            # Helper functions for plotting reconstruction results and benchmarking metrics, used by the web application
└── app.py                        # Dash web application for visualising reconstruction convergence
```

## Key Classes

### `Model`
Represents a cat state Wigner function.
```python
model = Model(gauss_left, gauss_center, gauss_right, phi, amp_left, amp_center)
density = model.get_density(x, y)
samples = model.sample_coordinates(number_of_samples=100)
```

### `BayesianModel`
Combines a `Model` with prior distributions for Bayesian inference.
```python
bayesian_model = BayesianModel(iw_left, iw_center, iw_right, 
                               mu_left_prior, mu_right_prior)
map_score = bayesian_model.maximum_a_posteriori(x, y, p, model, batch_size)
```

### `BayesianOptimization`
Trains a Bayesian model on observed data.
```python
bo = BayesianOptimization(bayesian_model, init_model, batch_size=10)
bo.notify(x, y, p)  # Record measurement
bo.optimize()       # Optimise parameters
```

### `Bootstrapping`
Manages bootstrapped resampling and active learning.
```python
sampler = Bootstrapping(bayesian_model, batch_size=10, n_models=10)
new_points = sampler.get_bootstrapping_measurement()
```

### Reconstruction with QuTiP

Runs the reconstruction loop using Wigner values computed from a simulated QuTiP density matrix. See the `Reconstruction with QuTiP data.ipynb` notebook for a complete usage example.

```python
reconstructor = QuTipReconstructor(dm, sampler)

reconstructor.exit_conditions = {
    "fidelity_threshold": my_threshold,
    "min_number_of_iterations": 20,
    "max_number_of_iterations": 100,
}

reconstructor.run(
    fidelity_func=my_function,
    plot_interactive=True,
    plot_steps=True,
    plot_final=False,
)
```

### Reconstruction with QM OPX

Runs the reconstruction loop using Wigner values measured on Quantum Machines OPX hardware.See the `Reconstruction with QM OPX.ipynb` notebook for a complete usage example.

```python
reconstructor = Reconstructor(
    qm_manager_instance,
    sampler,
    sequence_of_bosonic_state_creation_operations,
    parametrized_wigner,   # Creates a Wigner sequence for given I and Q values
    displacement_scaling,  # IQ-to-displacement scaling
    z_scaling,             # Scaling between integrated signal and Wigner values
)

reconstructor.exit_conditions = {
    "fidelity_threshold": my_threshold,
    "min_number_of_iterations": 20,
    "max_number_of_iterations": 50,
}

reconstructor.run(
    averages=100,
    readout_pulse="readout_pulse",  # Name of the readout pulse
    wait_time=640e-6,               # Delay between experiments
    fidelity_func=my_function,
)
```

## Quantum Machines Integration

The `qm_measurements` module provides a lightweight framework for controlling Quantum Machines hardware and orchestrating complex pulse sequences with mixed parameter sweeps.

For the reconstruction protocol, only `SimplifiedComplexSequences.py` is required. This module generates a QUA program for each set of Wigner parameters. As demonstrated in the example notebooks, `SimplifiedComplexSequences` can be used to conveniently define, generate, and execute a wide range of cQED experiments by specifying the corresponding sequence of operations.

The files `qm_driver.py`, `simplified_data_handling.py`, `simplified_measurement_base.py`, and `sequence_experiment.py` were refactored from a larger internal GitLab repository and are not required for the reconstruction protocol itself. However, they may be useful for users who wish to leverage `SimplifiedComplexSequences` within a more complete measurement framework, including automated execution and storage of multidimensional datasets in HDF5 format.

The authors acknowledge Romain Albert for the original implementation of the multidimensional parameter-sweeping framework across multiple instruments and experimental parameters, which served as the foundation for the aforementioned modules.

See the example notebooks for usage examples and typical workflows.


## References

- [Inverse-Wishart Distribution](https://en.wikipedia.org/wiki/Inverse-Wishart_distribution)
- QuTiP: [qutip.org](http://qutip.org)
## License
This project is licensed under the Apache License 2.0, http://www.apache.org/licenses/LICENSE-2.0

## Contact

usovavasilisa@gmail.com
