"""
Author: 
    Vasilisa Usova
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import norm

from core.bayesian_mixture_model import R, cov_from_sigma_parametrisation, cov_in_sigma_parametrisation


class GKPStateModel:
    """
    Gaussian-peak GKP state model.

    :param peak_s: integer lattice indices along the s direction
    :type peak_s: np.ndarray
    :param peak_t: integer lattice indices along the t direction
    :type peak_t: np.ndarray
    :param peak_means: mean vectors for each Gaussian peak
    :type peak_means: np.ndarray
    :param peak_covs: covariance matrices for each Gaussian peak
    :type peak_covs: np.ndarray
    :param envelope_mean: mean of the envelope Gaussian
    :type envelope_mean: np.ndarray
    :param envelope_cov: covariance of the envelope Gaussian
    :type envelope_cov: np.ndarray
    :param theta: rotation angle used to align the model axes
    :type theta: float
    """

    def __init__(self, peak_s, peak_t, peak_means, peak_covs, envelope_mean, envelope_cov, theta: float):
        """
        Initialize the model from lattice, peak and envelope parameters.

        :param peak_s: integer lattice indices along the s direction
        :type peak_s: np.ndarray
        :param peak_t: integer lattice indices along the t direction
        :type peak_t: np.ndarray
        :param peak_means: mean vectors for each Gaussian peak
        :type peak_means: np.ndarray
        :param peak_covs: covariance matrices for each Gaussian peak
        :type peak_covs: np.ndarray
        :param envelope_mean: mean of the envelope Gaussian
        :type envelope_mean: np.ndarray
        :param envelope_cov: covariance of the envelope Gaussian
        :type envelope_cov: np.ndarray
        :param theta: rotation angle used to align the model axes
        :type theta: float
        """
        self.peak_s = np.asarray(peak_s, dtype=int)
        self.peak_t = np.asarray(peak_t, dtype=int)
        self.peak_means = np.asarray(peak_means, dtype=float)
        self.peak_covs = np.asarray(peak_covs, dtype=float)
        self.envelope_mean = np.asarray(envelope_mean, dtype=float)
        self.envelope_cov = np.asarray(envelope_cov, dtype=float)
        self.theta = theta

        if self.peak_means.ndim == 1:
            self.peak_means = self.peak_means[None, :]
        if self.peak_covs.ndim == 2:
            self.peak_covs = self.peak_covs[None, :, :]

        sign = np.ones(np.shape(self.peak_s))
        sign_mask = np.logical_and(self.peak_s % 2 == 1, self.peak_t % 2 == 1)
        sign[sign_mask] = -1
        self._peak_weights = sign*GKPStateModel.gaussian_envelope(self.peak_means, self.envelope_mean, self.envelope_cov)
        self.amp = 1/np.sum(self._peak_weights)

        self._peak_inv_covs = np.linalg.inv(self.peak_covs)
        self._peak_logdets = np.array([np.linalg.slogdet(cov)[1] for cov in self.peak_covs], dtype=float)


    @staticmethod
    def get_from_parameters(parameters: list):
        """
        Construct a model from a flat parameter vector.

        Parameters are ordered as ``[sigma, delta, I_env, Q_env, theta]``.

        :param parameters: flat parameter vector defining the model
        :type parameters: list
        :returns: initialized GKP state model
        :rtype: GKPStateModel
        """
        sigma, delta = parameters[:2]
        ksi = 1 + (sigma*delta)**2
        mu_env = parameters[2:4]
        theta = parameters[4]

        delta_p = np.sqrt(0.5*ksi/np.pi)/sigma
        delta_q = np.sqrt(0.5/np.pi)/delta

        smax = int(3*delta_q)
        tmax = int(6*delta_p)

        s_vals = np.arange(-smax, smax + 1, dtype=int)
        t_vals = np.arange(-tmax, tmax + 1, dtype=int)
        s_grid, t_grid = np.meshgrid(s_vals, t_vals, indexing="ij")

        qs = s_grid*np.sqrt(np.pi)
        pt = 0.5*t_grid*np.sqrt(np.pi)/ksi
        radius = np.sqrt(qs ** 2 + pt ** 2)
        mask = radius <= 6 * np.max([delta_q, delta_p])
        qs_sel = qs[mask]
        pt_sel = pt[mask]
        shifts = np.stack([qs_sel.ravel(), pt_sel.ravel()], axis=1)
        peak_means = (np.asarray(mu_env, dtype=float) + shifts) @ R(theta)

        cov = cov_from_sigma_parametrisation(np.sqrt(0.5)*sigma, np.sqrt(0.5/ksi)*delta, -theta)
        peak_covs = np.repeat(cov[None, :, :], peak_means.shape[0], axis=0)

        envelope_mean = mu_env @ R(theta)
        envelope_cov = cov_from_sigma_parametrisation(delta_q*np.sqrt(np.pi), delta_p*np.sqrt(np.pi), theta)

        return GKPStateModel(
            peak_s=s_grid[mask].ravel(),
            peak_t=t_grid[mask].ravel(),
            peak_means=peak_means,
            peak_covs=peak_covs,
            envelope_mean=envelope_mean,
            envelope_cov=envelope_cov,
            theta=theta
        )

    def get_parameters(self):
        """
        Return the model parameters as a flat array in the following order:
            [sigma, delta, I_env, Q_env, theta]

        :returns: flattened parameter vector describing the current model
        :rtype: np.ndarray
        """
        rotated_back_cov_peak = R(self.theta) @ self.peak_covs[0] @ R(self.theta).T
        sigma = np.sqrt(2*rotated_back_cov_peak[0][0])

        rotated_back_cov_env = R(-self.theta) @ self.envelope_cov @ R(-self.theta).T
        delta = 1/np.sqrt(2*rotated_back_cov_env[0][0])

        middle_idx = len(self.peak_means)//2

        to_return = np.concatenate(
            [
                np.array([sigma, delta]),
                self.peak_means[middle_idx],
                np.array([self.theta]),
            ]
        )
        return to_return.real if np.iscomplexobj(to_return) else to_return

    @staticmethod
    def gaussian_envelope(coords: np.ndarray, mean: np.ndarray, cov: np.ndarray):
        """
        Evaluate the Gaussian envelope factor for the given coordinates.

        :param coords: target points at which the envelope is evaluated
        :type coords: np.ndarray
        :param mean: mean vector of the envelope Gaussian
        :type mean: np.ndarray
        :param cov: covariance matrix of the envelope Gaussian
        :type cov: np.ndarray
        :returns: envelope values evaluated at the provided coordinates
        :rtype: np.ndarray
        """
        coords = np.asarray(coords, dtype=float)
        mean = np.asarray(mean, dtype=float)
        cov = np.asarray(cov, dtype=float)
        inv_cov = np.linalg.inv(cov)
        diff = coords - mean
        quad = np.einsum("ni,ij,nj->n", diff, inv_cov, diff)
        values = np.exp(-0.5*quad)
        return values

    def get_density(self, x, y, threshold = 0.4):
        """
        Compute the model density on phase space coordinates.

        :param x: x coordinates at which to evaluate the density
        :type x: array-like
        :param y: y coordinates at which to evaluate the density
        :type y: array-like
        :param threshold: minimum absolute peak weight for inclusion in the sum
        :type threshold: float
        :returns: density values on the requested grid
        :rtype: np.ndarray
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        assert x.shape == y.shape

        output_shape = x.shape

        coords = np.stack([x.ravel(), y.ravel()], axis=1)

        if self.peak_means.size == 0:
            return np.zeros(output_shape, dtype=float)

        indices = np.abs(self._peak_weights) > threshold
        diff = np.expand_dims(coords, axis = 1) - np.expand_dims(self.peak_means[indices], axis = 0)
        quad = np.einsum("npi,pij,npj->np", diff, self._peak_inv_covs[indices], diff)
        gaussians = np.exp(-0.5*quad)/np.sqrt((2*np.pi)**2*np.exp(self._peak_logdets[indices])[None, :])
        total = np.sum(self._peak_weights[indices] * gaussians, axis = 1)
        return self.amp*total.reshape(output_shape)

    def sample_coordinates(self, number_of_samples: int = 1):
        """
        Sample coordinates from the model.

        :param number_of_samples: number of sample points to draw
        :type number_of_samples: int
        :returns: sampled coordinate arrays for the x and y components
        :rtype: tuple[np.ndarray, np.ndarray]
        """
        number_of_peaks = self.peak_means.shape[0] 
        parr = np.abs(self._peak_weights)
        parr[parr < 0.5] = 0

        probs = np.asarray(parr, dtype=float)
        probs = probs / np.sum(probs) if np.sum(probs) > 0 else np.ones(number_of_peaks) / number_of_peaks

        choice = np.random.choice(number_of_peaks, number_of_samples, p=probs, replace=True)
        choice = np.atleast_1d(choice).astype(int)
        samples = [np.random.multivariate_normal(self.peak_means[c], self.peak_covs[c]) for c in choice]
        return np.transpose(samples)

    def __str__(self):
        """
        Return a readable summary of the model configuration.

        :returns: formatted string describing the envelope, peaks, amplitude, and rotation
        :rtype: str
        """
        return f"""
        Envelope Gaussian: mean={self.envelope_mean},
                           cov={self.envelope_cov},
        Peak Gaussian: mean={self.peak_means},
                       cov={self.peak_covs},
        Amp: {self.amp},
        Rotation: {self.theta}
        """


class BayesianGKPStateModel:
    """
    Bayesian GKP state model.

    :param iw_wishart_peak: inverse-Wishart prior for the peak covariance
    :type iw_wishart_peak: Any
    :param iw_wishart_env: inverse-Wishart prior for the envelope covariance
    :type iw_wishart_env: Any
    :param mu_env_prior: prior distribution for the envelope mean
    :type mu_env_prior: Any
    :param theta: rotation angle for the model axes
    :type theta: float
    :param data_noise: standard deviation of the observational noise
    :type data_noise: float
    """

    def __init__(self, iw_wishart_peak: Any, iw_wishart_env: Any, mu_env_prior: Any, theta: float, data_noise: float = 0.1):
        """
        Initialize the Bayesian GKP state model.

        :param iw_wishart_peak: inverse-Wishart prior for the peak covariance
        :type iw_wishart_peak: Any
        :param iw_wishart_env: inverse-Wishart prior for the envelope covariance
        :type iw_wishart_env: Any
        :param mu_env_prior: prior distribution for the envelope mean
        :type mu_env_prior: Any
        :param theta: rotation angle for the model axes
        :type theta: float
        :param data_noise: standard deviation of the observational noise
        :type data_noise: float
        """
        self.iw_wishart_peak = iw_wishart_peak
        self.iw_wishart_env = iw_wishart_env
        self.mu_env_prior = mu_env_prior
        self.theta = theta
        self.data_noise = data_noise

    def get_maximum_likelihood_model(self):
        """
        Build a maximum-likelihood GKP model from the prior distributions.

        :returns: GKP state model obtained from the prior means and maximum likelihood covariance estimates
        :rtype: GKPStateModel
        """
        ml_peak_cov = self.iw_wishart_peak.get_maximum_likelihood_covariance()
        ml_env_cov = self.iw_wishart_env.get_maximum_likelihood_covariance()
        mu_env = self.mu_env_prior.mean

        sigma, _, __ = cov_in_sigma_parametrisation(ml_peak_cov)
        delta_q, delta_p, __ = cov_in_sigma_parametrisation(ml_env_cov)
        ksi = 1 + (delta_q * sigma) ** 2

        smax = int(4*np.sqrt(np.pi) / (np.sqrt(np.pi) / 2))
        tmax = int(4*np.sqrt(np.pi) / (np.sqrt(np.pi) / 4))

        gaussian_envelope_mean = np.array([0.0, 0.0])
        gaussian_envelope_cov = ml_env_cov
        peak_cov = R(-self.theta) @ ml_peak_cov @ R(-self.theta).T

        s_vals = np.arange(-smax, smax + 1, dtype=int)
        t_vals = np.arange(-tmax, tmax + 1, dtype=int)
        s_grid, t_grid = np.meshgrid(s_vals, t_vals, indexing="ij")

        qs = s_grid*np.sqrt(np.pi)
        pt = 0.5*t_grid*np.sqrt(np.pi)/ksi
        radius = np.sqrt(qs ** 2 + pt ** 2)
        mask = radius <= 6 * delta_q

        if not np.any(mask):
            raise Exception('Invalid prior. Unable to generate maximum likelihood model')
        else:
            s_sel = s_grid[mask]
            t_sel = t_grid[mask]
            qs_sel = qs[mask]
            pt_sel = pt[mask]

            shifts = np.column_stack([qs_sel, pt_sel])
            peak_means = (np.asarray(mu_env, dtype=float) + shifts) @ R(self.theta)
            peak_covs = np.repeat(peak_cov[None, :, :], peak_means.shape[0], axis=0)

        return GKPStateModel(
            peak_s=s_sel.ravel(),
            peak_t=t_sel.ravel(),
            peak_means=peak_means,
            peak_covs=peak_covs,
            envelope_mean=gaussian_envelope_mean,
            envelope_cov=gaussian_envelope_cov,
            theta=self.theta
        )

    def maximum_a_posteriori(self, x, y, p, model: GKPStateModel, batch_size: int, gamma: float = 1, summation: bool = False):
        """
        Calculate the maximum a posteriori score for observed data and a model.

        :param x: x coordinates of the observed data points
        :type x: array-like
        :param y: y coordinates of the observed data points
        :type y: array-like
        :param p: measured values associated with the observations
        :type p: array-like
        :param model: GKP model used to evaluate the observation likelihood
        :type model: GKPStateModel
        :param batch_size: number of observations used in the normalization
        :type batch_size: int
        :param gamma: regularization strength for the prior term
        :type gamma: float
        :param summation: if true, sum the log-likelihood instead of averaging it
        :type summation: bool
        :returns: maximum a posteriori objective value for the model
        :rtype: float
        """
        predictions = model.get_density(x, y)
        if summation:
            sample_likelihood = np.sum(norm.logpdf(p, loc=predictions, scale=self.data_noise))
        else:
            sample_likelihood = np.mean(norm.logpdf(p, loc=predictions, scale=self.data_noise))

        parameter_likelihood = (
            self.mu_env_prior.logpdf(model.envelope_mean)
            + self.iw_wishart_peak.logpdf(model.peak_covs[0])
            + self.iw_wishart_env.logpdf(model.envelope_cov)
        )
        return sample_likelihood / batch_size + gamma * parameter_likelihood * len(model.peak_means)
