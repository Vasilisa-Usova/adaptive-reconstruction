"""
Authors: 
    Samuele Tosatto
    Vasilisa Usova
"""

import numpy as np
from core.parametrized_iw import ParametrizedInverseWishart
from scipy.stats import multivariate_normal
from core.bayesian_mixture_model import BayesianModel
from core.parametrized_iw import ParametrizedInverseWishart


def get_invwishart_prior(ml_cov, belief):
    """
    Get the prior for the inverse wishart distribution

    :param ml_cov: maximum likelihood covariance
    :param belief: df - (dims - 1)
    :return: inverse Wishart distribution
    :rtype: ParametrizedInverseWishart
    """
    return ParametrizedInverseWishart(ParametrizedInverseWishart.get_from_maximum_likelihood_covariance(ml_cov, belief))


def get_default_prior(alpha: float = 3, phi: float = 0):
    """
    Get a Bayesian Model with default prior

    :param alpha: cat state size
    :type alpha: float, non-negative
    :param phi: cat state phase
    :type phi: float
    :returns: Bayesian Model
    :rtype: BayesianModel
    """
    # Where I believe are the centers of the three gaussians
    gauss_left = multivariate_normal(mean=np.array([-alpha, 0]), cov=np.eye(2) * 0.25)
    gauss_right = multivariate_normal(mean=np.array([alpha, 0]), cov=np.eye(2) * 0.25)

    # What I believe are the covariance matrices
    sigma_x = 0.5
    sigma_y = 0.25/sigma_x
    iw_left = get_invwishart_prior(np.diag([sigma_x**2, sigma_y**2]), 1)
    iw_right = get_invwishart_prior(np.diag([sigma_x**2, sigma_y**2]), 1)
    iw_center = get_invwishart_prior(np.diag([sigma_x**2, sigma_y**2]), 1)

    # The Gaussian Model
    bayesian_model = BayesianModel(iw_left, iw_center, iw_right, gauss_left, gauss_right, phi, 0.5, 0.5)

    return bayesian_model
