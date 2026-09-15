"""
Authors: 
    Vasilisa Usova
"""

from core.parametrized_iw import ParametrizedInverseWishart
from core.bayesian_mixture_model import cov_from_sigma_parametrisation, cov_in_sigma_parametrisation
from scipy.stats import norm, multivariate_normal
import numpy as np
from typing import Optional, Sequence, Any, Tuple
import matplotlib.pyplot as plt


class SqueezedStateModel:
    """
    Cat state Wigner function model.

    The model contains three Gaussian components, with the center
    component modulated by a cosine.
    """

    def __init__(self, gauss_left: Any, 
                 #amp_left: float = 0.5
                 ):
        """
        :param gauss_left: frozen multivariate_normal distribution for the left Gaussian
        :type gauss_left: scipy.stats._multivariate.multivariate_normal_frozen
        :param gauss_right: frozen multivariate_normal distribution for the right Gaussian
        :type gauss_right: scipy.stats._multivariate.multivariate_normal_frozen
        :param gauss_center: frozen multivariate_normal distribution for the center Gaussian
        :type gauss_center: scipy.stats._multivariate.multivariate_normal_frozen
        :param phi: cat state phase
        :type phi: float
        :param amp_left: amplitude of the left Gaussian
        :type amp_left: float
        :param amp_center: amplitude of the center Gaussian
        :type amp_center: float
        """
        self.gauss_left = gauss_left
        #self.amp_left = amp_left

    @staticmethod
    def get_from_parameters(parameters: list):
        """
        Construct a model from a flat parameter vector.

        :param parameters: model parameters in the following order:
            [I_L, Q_L, \sigma_x^L, \theta_L, A_L]
        :type parameters: list[float]
        :returns: Wigner function model constructed from parameters
        :rtype: Model
        """
        sigma_x = parameters[2]
        sigma_y = 0.25/parameters[2]
        gauss_left = multivariate_normal(mean=parameters[:2], cov=cov_from_sigma_parametrisation(sigma_x, sigma_y, parameters[3]))
        #amp_left = parameters[4]
      
        return SqueezedStateModel(gauss_left)#, amp_left)

    def get_parameters(self):
        """
        Return the model parameters as a flat numpy array.

        :returns: model parameters in the following order:
            [I_L, Q_L, \sigma_x^L, \theta_L, A_L]
        :rtype: np.ndarray
        """
        sigma_x, sigma_y, theta = cov_in_sigma_parametrisation(self.gauss_left.cov)
        to_return = np.concatenate([self.gauss_left.mean, 
                                    np.array([sigma_x, theta])])#, self.amp_left])])
        return to_return

    def get_density(self, x, y, gaussians_only = False):
        """
        Compute the Wigner function values on phase space coordinates.

        :param x: coordinates along the Re[\beta] axis (I-axis/x-axis)
        :type x: array-like or np.ndarray
        :param y: coordinates along the Im[\beta] axis (Q-axis/y-axis)
        :type y: array-like or np.ndarray
        :param gaussians_only: if True, return only the sum of the Gaussian components
        :type gaussians_only: bool
        :returns: Wigner function values at the given coordinates
        :rtype: np.ndarray
        """
        if len(x.shape) == 2:
            z = np.dstack([x, y])
        else:
            z = np.array([x, y]).T
        l_d = self.gauss_left.pdf(z)  if self.gauss_left else np.zeros(np.shape(x))
        return l_d
    
    def sample_coordinates(self, p: Optional[Sequence[float]] = None, number_of_samples: int = 1):
        """
        Sample coordinates from the model.

        :param p: optional mixture probabilities used to select one of the Gaussian components
        :type p: Optional[Sequence[float]]
        :param number_of_samples: number of points to sample
        :type number_of_samples: int
        :returns: sampled phase space points
        :rtype: np.ndarray
        """
        return np.transpose(self.gauss_left.rvs(number_of_samples))

    def __str__(self):
        # descriptive string of the model
        return f"""
        Squeezed Gaussian: mean={self.gauss_left.mean if self.gauss_left else None}, 
                           cov={self.gauss_left.cov if self.gauss_left else None}
        Theta: {self.theta}"""


class BayesianSqueezedStateModel:
    """
    Bayesian Model: takes into account prior distributions for Gaussians' parameters in Wigner Model

    """

    def __init__(self, iw_wishart_left: ParametrizedInverseWishart,
                 mu_left_prior: Any,
                 #amp_left: float = 0.5,
                 data_noise: float  = 0.1):
        
        """
        Bayesian model for a cat-state Wigner function.

        :param iw_wishart_left: inverse Wishart prior for the left Gaussian covariance
        :type iw_wishart_left: ParametrizedInverseWishart
        :param iw_wishart_center: inverse Wishart prior for the center Gaussian covariance
        :type iw_wishart_center: ParametrizedInverseWishart
        :param iw_wishart_right: inverse Wishart prior for the right Gaussian covariance
        :type iw_wishart_right: ParametrizedInverseWishart
        :param mu_left_prior: prior distribution for the left Gaussian mean
        :type mu_left_prior: scipy.stats._multivariate.multivariate_normal_frozen
        :param mu_right_prior: prior distribution for the right Gaussian mean
        :type mu_right_prior: scipy.stats._multivariate.multivariate_normal_frozen
        :param phi: cat state phase
        :type phi: float
        :param amp_left: amplitude of the left Gaussian
        :type amp_left: float
        :param amp_center: amplitude of the center Gaussian
        :type amp_center: float
        :param data_noise: assumed standard deviation of measurement noise
        :type data_noise: float
        """

        self.iw_wishart_left = iw_wishart_left
        self.mu_left_prior = mu_left_prior
        #self.amp_left = amp_left
        self.data_noise = data_noise

    def sample_model(self):
        """
        Sample a model from the prior distribution

        :returns: Wigner function model
        :rtype: Model
        """
        mu_left = self.mu_left_prior.rvs()
        gauss_left = self.iw_wishart_left.get_gaussian(mu_left)
        return SqueezedStateModel(gauss_left)#, self.amp_left)

    def get_maximum_likelihood_model(self):
        """
        Get a maximum likelihood model from the prior distribution

        :returns: Wigner function model
        :rtype: Model
        """
        return SqueezedStateModel(
            multivariate_normal(self.mu_left_prior.mean, self.iw_wishart_left.get_maximum_likelihood_covariance()),
        )
           # self.amp_left)

    def maximum_a_posteriori(self, x, y, p, 
                             model: SqueezedStateModel, 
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
        :type model: Model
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
        parameter_likelihood = self.mu_left_prior.logpdf(model.gauss_left.mean) + \
                               self.iw_wishart_left.logpdf(model.gauss_left.cov) 
        return sample_likelihood/batch_size + gamma * parameter_likelihood

