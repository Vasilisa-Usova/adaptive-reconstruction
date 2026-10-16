"""
Author:
    Vasilisa Usova
"""

from math import comb, factorial
from typing import Any, List

import numpy as np
from scipy.special import eval_genlaguerre
from core.bayesian_mixture_model import R
from scipy.stats import beta, multivariate_normal, norm
from core.sampling_base import ProposalPDFUniform, rejection_sampling

class FockModelPDF():

    def __init__(self, model, x_lin, y_lin):
        self.model = model
        self.x_lin =  x_lin
        self.y_lin = y_lin
        self.dx, self.dy = np.mean(np.diff(self.x_lin)), np.mean(np.diff(self.y_lin))
        self.mesh = np.power(self.model.get_density(*np.meshgrid(self.x_lin, self.y_lin)), 2)
        self.max = np.max(self.mesh)
        self.min = np.min(self.mesh)
        self.norm = np.sum(self.mesh)*self.dx*self.dy

    def __call__(self, x, y):
        return np.power(self.model.get_density(x, y), 2)/self.norm

def decorate_parameters(func):
    def inner(parameters):
        if len(parameters) > 2:
            fock_compoments = []
            for i in range(int(len(parameters[3:])/3)):
                fock_compoments.append(tuple(parameters[(i + 1)*3:(i + 2)*3]))
            return func([tuple(parameters[:3]), fock_compoments])
        else:
            return func(parameters)
    return inner

class FockSuperpositionModel:
    """
    Wigner function model for superposition of Fock states.
    """

    DEFAULT_N_MAX = 2
    DEFAULT_K_MAX = 30
    eps = 1e-3

    def __init__(self,
                 displacement: Any,
                 #theta: float,
                 fock_components: List = [0, 4],
                 fock_phases: List = [0],
                 fock_amps: List = [1/np.sqrt(2)],
                 k_max = DEFAULT_K_MAX):
        """
        :param displacement: phase-space displacement of the state
        :type displacement: array-like
        :param theta: rotation angle of the state in phase space
        :type theta: float
        :param fock_components: Fock numbers contributing to the state
        :type fock_components: array-like of int
        :param fock_phases: phases associated with each Fock component
        :type fock_phases: array-like of float
        :param fock_amps: amplitudes of the Fock components in the decomposition
        :type fock_amps: array-like of float
        """
        assert len(fock_amps) + 1 == len(fock_components) 
        assert len(fock_phases) == len(fock_amps) 
        self.displacement = displacement
        #self.theta = theta
        self.k_max = k_max
        '''self.phases, self.amps, self.fock_components = [], [], []
        self.num_of_components = len(fock_components)
        self.k_max = k_max
        for i in range(self.num_of_components):
            an = np.sqrt(1 - np.sum(self.amps*np.array(self.amps).T)) if i == self.num_of_components - 1 else fock_components[i][2]
            n, phin = fock_components[i][:2]
            self.amps.append(an)
            self.phases.append(np.exp(1j*phin))
            self.fock_components.append(n)
        print(self.amps, self.phases)
        self.coefs = np.array(self.amps)*np.array(self.phases)
        self.fock_components = np.array(self.fock_components)
        '''
        self.fock_components = np.asarray(fock_components, dtype = int)
        self.phases = np.asarray(list(fock_phases) + [0], dtype = float)
        self.amps = list(fock_amps)
        self.amps.append(np.sqrt(1 - np.sum(fock_amps*np.array(fock_amps).T)) if (1 - np.sum(fock_amps*np.array(fock_amps).T)) > 1e-3 else 0)
        self.amps = np.asarray(self.amps, dtype = float)
        self.coefs = np.array(self.amps)*np.exp(1j*np.array(self.phases))

    @staticmethod
    def get_from_parameters(parameters):
        """
        Construct a model from a flat parameter vector.

        :param parameters: model parameters in the following order:
            [I, Q, theta, phi_1, phi_2, ..., phi_{N-1}, amp_1, amp_2, ..., amp_{N-1}, n_1, n_2, ..., n_N]
        :type parameters: array-like of float
        :returns: Wigner function model constructed from the given parameters
        :rtype: FockSuperpositionModel
        """
        displacement = parameters[:2]
        #theta = parameters[2]
        fock_components = []
        num_of_components = int((len(parameters[2:]) + 2)/3)
        fock_phases = parameters[2:2 + num_of_components - 1]
        fock_amps = parameters[2 + num_of_components - 1:2 + 2*num_of_components - 2]
        fock_components = parameters[-num_of_components:]
        return FockSuperpositionModel(displacement, fock_components, fock_phases, fock_amps)

    def get_parameters(self):
        """
        Return the model parameters as a flat numpy array.

        :returns: model parameters in the following order:
            [I, Q, theta, phi_1, ..., phi_{N-1}, amp_1, ..., amp_{N-1}, n_1, ..., n_N]
        :rtype: np.ndarray
        """
        to_return = np.concatenate([
            np.asarray(self.displacement, dtype=float),
            #np.array([self.theta]),
            np.array(self.phases[:-1]),
            np.array(self.amps[:-1]), 
            np.array(self.fock_components)
        ])
        return to_return.real if np.iscomplexobj(to_return) else to_return
    
    def chi_nk(self, k: int, n: int, alpha: np.ndarray):
        """
        Wigner kernel element for |m><n| in the Fock basis.
        """
        abs2 = np.abs(alpha) ** 2
        #prefactor = (2 / np.pi) * np.exp(-2 * abs2)
        if n >= k:
            return np.sqrt(factorial(k) / factorial(n)) * \
                np.exp(-0.5*abs2) * alpha ** (n - k) * eval_genlaguerre(k, n - k, abs2)
        return np.sqrt(factorial(n) / factorial(k)) * \
            np.exp(-0.5*abs2) * (-np.conjugate(alpha)) ** (k - n) * eval_genlaguerre(n, k - n, abs2)

    def _wigner_fock_elements_for_k(self, k, alpha):
        #return self.coefs[:, None] * self.chi_nk_vectorized(k, self.fock_components, alpha)
        return np.array([cn*self.chi_nk(k, n, alpha) for cn, n in zip(self.coefs, self.fock_components)]) 

    def get_density(self, x, y, **kwargs):
        """
        Compute the Wigner function values on phase space coordinates.

        :param x: coordinates along the Re[\beta] axis (I-axis/x-axis)
        :type x: array-like or np.ndarray
        :param y: coordinates along the Im[\beta] axis (Q-axis/y-axis)
        :type y: array-like or np.ndarray
        :returns: Wigner function values at the given coordinates
        :rtype: np.ndarray
        """
        #if len(x.shape) == 2:
        #    z = np.dstack([x, y])
        #else:
        #    z = np.array([x, y]).T
        z = (x + 1j*y)/np.sqrt(2)
        alpha = (z - (self.displacement[0] + 1j * self.displacement[1]))# * np.exp(-1j * self.theta) required if the code is not rotationally symmetric
        density = np.zeros(np.shape(z), dtype=float)
        for k in range(self.k_max + 1):
            sum_over_k = np.sum(self._wigner_fock_elements_for_k(k, alpha), axis=0)
            density += ((-1)**k)*np.abs(sum_over_k)**2
            #print(k, sum_over_k)
        return 1/np.pi * density

    def sample_coordinates(self, number_of_samples: int = 1):
        """
        Sample coordinates from the model.

        :param number_of_samples: number of points to sample
        :type number_of_samples: int
        :returns: sampled phase space points
        :rtype: list[np.ndarray]
        """
        #probabilities = np.real(np.diag(self.density_matrix))
        #probabilities = probabilities / np.sum(probabilities)
        #probabilities = np.random.binomial()
        #samples = np.random.choice(self.n_max + 1, size=number_of_samples, p=probabilities, replace=True)
        x_lin =  np.linspace(-3*np.sqrt(np.pi), 3*np.sqrt(np.pi), 601)
        y_lin = np.linspace(-3*np.sqrt(np.pi), 3*np.sqrt(np.pi), 601)
        proposal_pdf = ProposalPDFUniform(np.min(x_lin), np.max(x_lin), np.min(y_lin), np.max(y_lin))
        target_pdf = FockModelPDF(self, x_lin, y_lin)
        x, y = rejection_sampling(proposal_pdf, target_pdf, number_of_samples)
        return x, y
        #samples = np.random.binomial(self.k_max, self.eta, number_of_samples)
        #angles = np.random.uniform(0, 2 * np.pi, size=number_of_samples)
        #radii = np.sqrt(samples / 2.0)
        #radii = np.clip(radii + np.random.normal(scale=0.2, size=samples), 0, None)
        #x = radii * np.cos(angles)
        #y = radii * np.sin(angles)
        #return [x, y]

    def __str__(self):
        # descriptive string of the model
        return f"""
        Binomial State: displacement={self.displacement},
                        theta={self.theta},
                        k_max={self.k_max},
                        """


class BayesianFockSuperpStateModel:
    """
    Bayesian model for the superposition of Fock states Wigner function.
    """

    def __init__(self,
                 mu_prior: Any,
                 amp_prior: Any,
                 #theta_prior: Any,
                 fock_components: List = [0, 4],
                 data_noise: float = 0.1):
        """
        :param mu_prior: prior distribution for the displacement mean
        :type mu_prior: scipy.stats._multivariate.multivariate_normal_frozen
        :param amp_prior: prior distribution for the coefficients of Fock components
        :type amp_prior: scipy.stats distribution
        :param fock_components: Fock components of the state
        :type fock_components: list[float]
        :param data_noise: assumed standard deviation of measurement noise
        :type data_noise: float
        """
        self.mu_prior = mu_prior
        self.amp_prior = amp_prior
        #self.theta_prior = theta_prior
        self.fock_components = fock_components
        self.data_noise = data_noise

    def get_maximum_likelihood_model(self):
        """
        Get a maximum-likelihood model from the prior distribution.

        :returns: Wigner function model
        :rtype: FockSuperpositionModel
        """
        displacement = self.mu_prior.mean
        #theta = self.theta_prior.mean()
        p = np.sqrt(1/len(self.fock_components))
        fock_comp_list = [(n, 0, p) for n in self.fock_components]
        fock_amp_list = [p for _ in self.fock_components]
        fock_phase_list = [0 for _ in self.fock_components]
        return FockSuperpositionModel(displacement, self.fock_components, fock_phase_list[:-1], fock_amp_list[:-1])

    def maximum_a_posteriori(self, x, y, p,
                             model: FockSuperpositionModel,
                             batch_size: int,
                             gamma: float = 1,
                             summation: bool = False):
        """
        Calculate the maximum a posteriori score for observed data and a candidate model.

        :param x: phase space coordinates along Re(\beta) (I)
        :type x: array-like or np.ndarray
        :param y: phase space coordinates along Im(\beta) (Q)
        :type y: array-like or np.ndarray
        :param p: measured Wigner values at the given coordinates
        :type p: array-like or np.ndarray
        :param model: candidate Wigner function model
        :type model: BinomialStateModel
        :param batch_size: number of measurements in the current batch
        :type batch_size: int
        :param gamma: coefficient weighting the prior relative to the likelihood
        :type gamma: float
        :param summation: if True, use the sum of log-likelihoods; otherwise use the mean
        :type summation: bool
        :returns: posterior score for the candidate model
        :rtype: float
        """
        predictions = model.get_density(x, y)
        if summation:
            sample_likelihood = np.sum(norm.logpdf(p, loc=predictions, scale=self.data_noise))
        else:
            sample_likelihood = np.mean(norm.logpdf(p, loc=predictions, scale=self.data_noise))
        parameter_likelihood = self.mu_prior.logpdf(model.displacement) + \
                               np.sum(self.amp_prior.logpdf(model.amps))
                               #self.theta_prior.logpdf(model.theta)
        return sample_likelihood / batch_size + gamma * parameter_likelihood