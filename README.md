# Adaptive State Reconstruction for Bosonic Qunatum States

A Python toolkit for reconstructing quantum states from measurement data using Bayesian inference, bootstrapped uncertainty estimation, and active learning via Boltzmann sampling. Designed for phase space representations of cat states using Wigner functions.

## Features

- **Bayesian Optimization**: Maximum a posteriori parameter estimation by incorporating inverse Wishart and Multivariante normal priors into physics-informed model
- **Bootstrapped Uncertainty**: Quantify reconstruction uncertainty through bootstrap resampling
- **Active Learning**: Boltzmann-weighted sampling to select optimal measurement points

## Installation

### Requirements
- Python 3.11+
- NumPy, SciPy, Matplotlib, Plotly, qm-qua (for QM code), qutip (for qutip-simulated data)

### Setup

```bash
# Create environment
conda create -n myenv python=3.11
conda activate myenv

# Install dependencies
pip install numpy scipy matplotlib dash

# Optional: QuTiP for simulations
pip install qutip

# Optional: QuTiP for simulations
pip install qm-qua
```

### Jupyter Notebooks

- `Reconstruction with QuTip data.ipynb` – Full reconstruction pipeline for QuTip-simulated data
- `Reconstruction with QM OPX.ipynb` – Full pipeline for the experimental reconstruction of the cat state using QM OPX hardware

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

example_data/
└── all_pulses_292_cat_3.qu       # Sample QuTiP data file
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
bo.optimize()       # Optimize parameters
```

### `Bootstrapping`
Manages bootstrapped resampling and active learning.
```python
sampler = Bootstrapping(bayesian_model, batch_size=10, n_models=10)
new_points = sampler.get_bootstrapping_measurement()
```

## References

- [Inverse-Wishart Distribution](https://en.wikipedia.org/wiki/Inverse-Wishart_distribution)
- QuTiP: [qutip.org](http://qutip.org)
## License


## Contact

usovavasilisa@gmail.com
