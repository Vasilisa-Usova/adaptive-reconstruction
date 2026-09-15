"""
Authors: 
    Vasilisa Usova
"""

from core.parametrized_iw import ParametrizedInverseWishart
from core.bayesian_mixture_model import cov_from_sigma_parametrisation, cov_in_sigma_parametrisation, R
from scipy.stats import norm, multivariate_normal
import numpy as np
from typing import Optional, Sequence, Any, Tuple
import matplotlib.pyplot as plt

th = 0.1

class GKPStateModel:
    """
    Cat state Wigner function model.

    The model contains three Gaussian components, with the center
    component modulated by a cosine.
    """

    def __init__(self, gaussian_peaks: Any, 
                 gaussian_envelope: Any,
                 smax: int, 
                 theta: float,
                 amp: float,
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
        self.gaussian_peaks = gaussian_peaks
        self.gaussian_envelope = gaussian_envelope
        self.smax = smax
        self.theta = theta
        self.amp = amp

    @staticmethod
    def get_from_parameters(parameters: list):
        """
        Construct a model from a flat parameter vector.

        :param parameters: model parameters in the following order:
            [V_xp, \theta_p, V_xe, \theta_e, I_env, Q_env, amp]
        :type parameters: list[float]
        :returns: Wigner function model constructed from parameters
        :rtype: Model
        """
        
        sigma_p, sigma_e = parameters[:2]
        mu_env = parameters[2:4]
        theta, amp = parameters[4:6]
        smax = int(np.rint(3*sigma_e))
        gaussian_peaks = []
        sigma_p2 = 1/(sigma_p)
        gaussian_envelope = multivariate_normal(mean = mu_env, cov = np.diag([sigma_e**2, sigma_e**2]), allow_singular  = True)
        for s in range(-smax, smax + 1):
            for t in range(-smax, smax + 1):
                qs = s*np.sqrt(np.pi)
                qt = 0.5*t*np.sqrt(np.pi)
                if gaussian_envelope.pdf(np.dstack((qs, qt))) > th*gaussian_envelope.pdf(np.dstack((0, 0))):
                    gaussian_peaks.append({'s': s, 't': t, 'peak': multivariate_normal(mean = (np.array(mu_env) + np.array([qs, qt])) @ R(theta), 
                                                                                        cov=np.diag([sigma_p**2, sigma_p2**2]), allow_singular  = True)})
        return GKPStateModel(gaussian_peaks, gaussian_envelope, smax, theta, amp)

    def get_parameters(self):
        """
        Return the model parameters as a flat numpy array.

        :returns: model parameters in the following order:
            [V_xp, V_xq, \theta_p, V_xe, V_ye, \theta_e, I_env, Q_env]
        :rtype: np.ndarray
        """
        sigma_p = np.sqrt(np.min(self.gaussian_peaks[0]['peak'].cov[0]))
        sigma_e = np.sqrt(np.min(self.gaussian_envelope.cov[0]))
        to_return = np.concatenate([np.array([sigma_p, sigma_e]), self.gaussian_envelope.mean, np.array([self.theta, self.amp])])
        if np.iscomplexobj(to_return):
            print(to_return)
            return to_return.real
        else:
            return to_return
        

    def get_density(self, x, y):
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
        sum = 0
        cenv = self.gaussian_envelope.pdf(z)
        for peak_dict in self.gaussian_peaks:
            s = peak_dict['s'] # int((peak.mean[0] - self.gaussian_envelope.mean[0])/(np.sqrt(np.pi)))
            t = peak_dict['t'] #int((peak.mean[1] - self.gaussian_envelope.mean[1])/(0.5*np.sqrt(np.pi)))
            sign = -1 if s % 2 == 1 and t % 2 == 1 else 1
            sum += sign*peak_dict['peak'].pdf(z)#*np.cos((qs - qt)*y)
        return self.amp*cenv*sum
    
    def sample_coordinates(self, number_of_samples: int = 1):
        """
        Sample coordinates from the model.

        :param number_of_samples: number of points to sample
        :type number_of_samples: int
        :returns: sampled phase space points
        :rtype: np.ndarray
        """
        number_of_peaks = len(self.gaussian_peaks)
        parr = []
        for peak_dict in self.gaussian_peaks:
            qs, qt = peak_dict['peak'].mean#[0]/(np.sqrt(np.pi)), #peak.mean[1]/(0.5*np.sqrt(np.pi))
            if self.gaussian_envelope.pdf(np.dstack((qs, qt))) > 0.5*self.gaussian_envelope.pdf(np.dstack(self.gaussian_envelope.mean)):
                parr.append(self.gaussian_envelope.pdf(np.dstack((qs, qt))))
            else:
                parr.append(0)
        choice = np.random.choice(number_of_peaks, number_of_samples, p=np.array(parr)/np.sum(parr), replace=True)
        choice = np.atleast_1d(choice).astype(int)
        return np.transpose([self.gaussian_peaks[c]['peak'].rvs() for c in choice])

    def __str__(self):
        # descriptive string of the model
        return f"""
        Envelope Gaussian: mean={self.gaussian_envelope.mean}, 
                           cov={self.gaussian_envelope.cov},
        Peak Gaussian Covariance: cov={self.gaussian_peaks['peak'][0].cov},
        Amp: {self.amp},
        Rotation: {self.theta}"""


class BayesianGKPStateModel:
    """
    Bayesian Model: takes into account prior distributions for Gaussians' parameters in Wigner Model

    """

    def __init__(self, iw_wishart_peak: ParametrizedInverseWishart,
                 iw_wishart_env: ParametrizedInverseWishart,
                 mu_env_prior: Any,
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

        self.iw_wishart_peak = iw_wishart_peak
        self.iw_wishart_env = iw_wishart_env
        self.mu_env_prior = mu_env_prior
        #self.amp_left = amp_left
        self.data_noise = data_noise

    def sample_model(self):
        """
        Sample a model from the prior distribution

        :returns: Wigner function model
        :rtype: Model
        """
        #mu_left = self.mu_left_prior.rvs()
        #gauss_left = self.iw_wishart_left.get_gaussian(mu_left)
        #return SqueezedStateModel(gauss_left)#, self.amp_left)


    def get_maximum_likelihood_model(self):
        """
        Get a maximum likelihood model from the prior distribution

        :returns: Wigner function model
        :rtype: Model
        """
        mlcov_env = self.iw_wishart_env.get_maximum_likelihood_covariance()
        lmcov_peak = self.iw_wishart_peak.get_maximum_likelihood_covariance()
        sigma_xe, sigma_ye, theta_e = cov_in_sigma_parametrisation(mlcov_env)
        sigma_xp, sigma_yp, theta_p = cov_in_sigma_parametrisation(lmcov_peak)
        mu_env = self.mu_env_prior.mean
        ml_params = [sigma_xp, sigma_xe, *mu_env, 0, 1]
        unnorm_model = GKPStateModel.get_from_parameters(ml_params)
        #smax = int(np.rint(2*sigma_xe))
        #gaussian_peaks = []
        #sum_norm = 0
        xy_lin = 10
        n = 1001
        x_mesh, y_mesh = np.meshgrid(np.linspace(-xy_lin, xy_lin, n), np.linspace(-xy_lin, xy_lin, n))
        #sz_mesh = np.dstack([x_mesh, y_mesh])
        norm = np.sum(unnorm_model.get_density(x_mesh, y_mesh))*(2*xy_lin/n)**2
        ml_params[-1] = 1/norm
        """gaussian_envelope = multivariate_normal(mu_env, mlcov_env)
        for s in range(-smax, smax + 1):
            for t in range(-smax, smax + 1):
                qs = s*np.sqrt(np.pi)
                qt = 0.5*t*np.sqrt(np.pi)
                if gaussian_envelope.pdf(np.dstack((qs, qt))) > th*gaussian_envelope.pdf(np.dstack((0, 0))):
                    gaussian_peaks.append(multivariate_normal(mean = np.array(mu_env) + np.array([qs, qt]), cov=lmcov_peak))
                    sign = -1 if s % 2 == 1 and t % 2 == 1 else 1
                    #sum_norm += (-1)**(s*t)*gaussian_peaks[-1].pdf(z_mesh)
                    sum_norm += sign*gaussian_peaks[-1].pdf(z_mesh)
        sum_norm *= gaussian_envelope.pdf(z_mesh)*(2*xy_lin/n)**2"""
        return GKPStateModel.get_from_parameters(ml_params)
    
    def maximum_a_posteriori(self, x, y, p, 
                             model: GKPStateModel, 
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
        parameter_likelihood = self.mu_env_prior.logpdf(model.gaussian_envelope.mean) + \
                               self.iw_wishart_peak.logpdf(model.gaussian_peaks[0]['peak'].cov) + \
                               self.iw_wishart_env.logpdf(model.gaussian_envelope.cov)
        #print('PL: ', parameter_likelihood, 'SL: ', sample_likelihood, 'G: ', gamma)
        return sample_likelihood/batch_size + gamma * parameter_likelihood

