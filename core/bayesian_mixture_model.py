"""
Authors: 
    Samuele Tosatto
    Vasilisa Usova
"""

from core.parametrized_iw import ParametrizedInverseWishart
from scipy.stats import norm, multivariate_normal
import numpy as np
from typing import Optional, Sequence, Any, Tuple
import matplotlib.pyplot as plt

damping_coeff = 1E-7

def R(alpha: float):
    """
    Rotation matrix 
    
    :param alpha: rotation angle
    :type alpha: float
    :returns: rotation matrix
    :rtype: np.ndarray (2x2)
    """
    return np.array([[np.cos(alpha), -np.sin(alpha)], [np.sin(alpha), np.cos(alpha)]])

def cov_from_sigma_parametrisation(sigma_x: float, sigma_y: float, theta: float):
    """
    Calculate a 2x2 covariance matrix from principal axis standard deviations and a rotation angle.

    :param sigma_x: std along a 1st principle axis
    :type sigma_x: float, non-negative
    :param sigma_y: std along a 2nd principle axis
    :type sigma_y: float, non-negative
    :param theta: rotation angle with respect to the Cartesian x-axis
    :returns: covariance matrix
    :rtype: np.ndarray (2x2)
    """
    if sigma_x > sigma_y:
        sigma_x, sigma_y = sigma_y, sigma_x
        if theta > 0:
            theta -= np.pi/2
        else:
            theta += np.pi/2
    return R(theta) @ np.array([[sigma_x**2, 0], [0, sigma_y**2]]) @ R(theta).T

def cov_in_sigma_parametrisation(cov_matrix: np.ndarray):
    """
    Parametrize a covariance matrix in terms of principal axis standard deviations and rotation.

    :param cov_matrix: covariance matrix, either shape (2, 2) or convertible to (2, 2)
    :type cov_matrix: np.ndarray
    :returns: standard deviations along the principal axes and the rotation angle
    :rtype: tuple[float, float, float]
    """
    eigvals, eigvecs = np.linalg.eig(np.reshape(cov_matrix, (2, 2)))
    idx = np.argsort(eigvals)
    e1, e2 = eigvals[idx]
    v1, v2 = eigvecs[:, idx].T
    #y_axis = [0, 1]
    #x_axis = [1, 0]
    # if the vector is in 2/3 quadrants instead of 1/4
    if v1[0] < 0: 
        v1 = -v1
    theta = np.arctan(v1[1]/v1[0]) if np.abs(v1[0]) > 1e-5 else np.pi/2*np.sign(v1[1])
    sigma_x, sigma_y = np.sqrt(e1), np.sqrt(e2)
    return (sigma_x, sigma_y, theta)


class Model:
    """
    Cat state Wigner function model.

    The model contains three Gaussian components, with the center
    component modulated by a cosine.
    """

    def __init__(self, gauss_left: Any, 
                 gauss_center: Any, 
                 gauss_right: Any, 
                 phi: float, 
                 amp_left: float = 0.5, 
                 amp_center: float = 0.5):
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
        self.amp_left = amp_left
        self.gauss_right = gauss_right
        self.gauss_center = gauss_center
        self.amp_center = amp_center
        self.phi = phi

    @property
    def theta(self):
        """
        Rotation angle of the centre Gaussian
        """
        if np.abs(self.gauss_right.mean[0] - self.gauss_left.mean[0]) < 1e-3:
            return np.pi/2
        else:
            return np.arctan((self.gauss_right.mean[1] - self.gauss_left.mean[1])/(self.gauss_right.mean[0] - self.gauss_left.mean[0]))

    @property
    def amp_right(self):
        """
        Amplitude of the right Gaussian
        """
        return 1 - self.amp_left

    @staticmethod
    def get_from_parameters(parameters: list):
        """
        Construct a model from a flat parameter vector.

        :param parameters: model parameters in the following order:
            [I_L, Q_L, \sigma_x^L, \sigma_y^L, \theta_L,
             I_R, Q_R, \sigma_x^R, \sigma_y^R, \theta_R,
             \sigma_x^C, \sigma_y^C, \theta_C,
             A_L, A_R, \phi]
        :type parameters: list[float]
        :returns: Wigner function model constructed from parameters
        :rtype: Model
        """
        gauss_left = multivariate_normal(mean=parameters[:2], cov=cov_from_sigma_parametrisation(*parameters[2:5]), allow_singular = True)
        if len(parameters) > 6: # optimizing cat, not coherent state
            gauss_right = multivariate_normal(mean=parameters[5:7], cov=cov_from_sigma_parametrisation(*parameters[7:10]), allow_singular = True) 
            x_c = 0.5*(parameters[0] + parameters[5])
            y_c = 0.5*(parameters[1] + parameters[6])
            try:
                gauss_center = multivariate_normal(mean=(x_c, y_c), cov=cov_from_sigma_parametrisation(*parameters[10:13]), allow_singular = True)  
            except:
                raise Exception('central gaussian', parameters[10:13], '\n', cov_from_sigma_parametrisation(*parameters[10:13]))
            phi = parameters[13] 
            amp_left = parameters[14] 
            amp_center = parameters[15] 
        return Model(gauss_left, gauss_center, gauss_right, phi, amp_left, amp_center)

    def get_parameters(self):
        """
        Return the model parameters as a flat numpy array.

        :returns: model parameters in the following order:
            [I_L, Q_L, \sigma_x^L, \sigma_y^L, \theta_L,
             I_R, Q_R, \sigma_x^R, \sigma_y^R, \theta_R,
             \sigma_x^C, \sigma_y^C, \theta_C,
             A_L, A_R, \phi]
        :rtype: np.ndarray
        """
        to_return = np.concatenate([self.gauss_left.mean, cov_in_sigma_parametrisation(self.gauss_left.cov),
                                    self.gauss_right.mean, cov_in_sigma_parametrisation(self.gauss_right.cov),
                                    cov_in_sigma_parametrisation(self.gauss_center.cov),
                                    np.array([self.phi]), 
                                    np.array([self.amp_left]),
                                    np.array([self.amp_center])])
        if np.iscomplexobj(to_return):
            print(to_return)
            return to_return.real
        else:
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

        r_d = self.gauss_right.pdf(z) if self.gauss_right else np.zeros(np.shape(x))
        c_d = self.gauss_center.pdf(z) if self.gauss_center else np.zeros(np.shape(x))
        l_d = self.gauss_left.pdf(z)  if self.gauss_left else np.zeros(np.shape(x))
        alpha = np.sqrt(np.sum(np.power(self.gauss_right.mean - self.gauss_left.mean, 2)))/2
        Norm = 2/(2 - 2*np.cos(self.phi)*np.exp(-2*alpha**2))
        if (self.amp_center is not None)  and (self.phi is not None): # if it is cat, not coherent
            rot = R(self.theta)
            z -= self.gauss_center.mean
            cos = 2 * np.cos(4 * ((alpha * z) @ rot)[..., 1] + self.phi)
        else: # coherent state
            cos = np.zeros(np.shape(x))
        if gaussians_only: 
            return (self.amp_right*r_d + self.amp_left*l_d)
        else: # cat state
            return Norm*(self.amp_right*r_d + self.amp_left*l_d - self.amp_center*cos*c_d)

    def plot_density(self, fig, ax, x, y, resolution=400):
        #x = np.linspace(-x_lim, x_lim, resolution)
        #y = np.linspace(-y_lim, y_lim, resolution)
        X, Y = np.meshgrid(x, y)
        Z = self.get_density(X, Y)
        pcm = ax.contourf(X, Y, Z, levels=100, cmap='RdBu_r', vmin = -2/np.pi, vmax = 2/np.pi)
        # set colorbar
        #cbar = fig.colorbar(pcm, ax=ax)
        #cbar.set_label('Density')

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
        sample_to_return = []
        if self.gauss_left:
            sample_to_return.append(self.gauss_left)
        if self.gauss_center:
            sample_to_return.append(self.gauss_center)
        if self.gauss_right:
            sample_to_return.append(self.gauss_right)
        if p is None and len(sample_to_return) == 3:
            choice = np.random.choice(len(sample_to_return), number_of_samples, p=[1/3, 1/3, 1/3], replace=True)
        else:
            choice = np.random.choice(len(sample_to_return), number_of_samples, p=p)
        choice = np.atleast_1d(choice).astype(int)
        return np.transpose([sample_to_return[c].rvs() for c in choice])

    def __str__(self):
        # descriptive string of the model
        return f"""
        Left Gaussian: mean={self.gauss_left.mean if self.gauss_left else None}, 
                       cov={self.gauss_left.cov if self.gauss_left else None}
        Center Gaussian: mean={self.gauss_center.mean if self.gauss_center else None},
                         cov={self.gauss_center.cov if self.gauss_center else None}
        Right Gaussian: mean={self.gauss_right.mean if self.gauss_right else None},
                        cov={self.gauss_right.cov if self.gauss_right else None}
        Theta: {self.theta}
        Phi: {self.phi}"""


class BayesianModel:
    """
    Bayesian Model: takes into account prior distributions for Gaussians' parameters in Wigner Model

    """

    def __init__(self, iw_wishart_left: ParametrizedInverseWishart,
                 iw_wishart_center: ParametrizedInverseWishart,
                 iw_wishart_right: ParametrizedInverseWishart,
                 mu_left_prior: Any,
                 mu_right_prior: Any,
                 phi: float = 0,
                 amp_left: float = 0.5,
                 amp_center: float = 0.5,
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
        self.iw_wishart_center = iw_wishart_center
        self.iw_wishart_right = iw_wishart_right
        self.mu_left_prior = mu_left_prior
        self.mu_right_prior = mu_right_prior
        #self.mu_center_prior = 0.5*(self.mu_right_prior.mean + self.mu_left_prior.mean)
        self.phi = phi
        self.amp_left = amp_left
        self.amp_center  = amp_center
        self.data_noise = data_noise

    def sample_model(self):
        """
        Sample a model from the prior distribution

        :returns: Wigner function model
        :rtype: Model
        """
        mu_left = self.mu_left_prior.rvs()
        mu_right = self.mu_right_prior.rvs()
        mu_center = 0.5*(mu_left + mu_right)
        gauss_left = self.iw_wishart_left.get_gaussian(mu_left)
        gauss_right = self.iw_wishart_right.get_gaussian(mu_right)
        gauss_center = self.iw_wishart_center.get_gaussian(mu_center)
        return Model(gauss_left, gauss_center, gauss_right, self.phi, self.amp_left, self.amp_center)

    def get_maximum_likelihood_model(self):
        """
        Get a maximum likelihood model from the prior distribution

        :returns: Wigner function model
        :rtype: Model
        """
        return Model(
            multivariate_normal(self.mu_left_prior.mean, self.iw_wishart_left.get_maximum_likelihood_covariance()),
            multivariate_normal(0.5*(self.mu_right_prior.mean + self.mu_left_prior.mean), self.iw_wishart_center.get_maximum_likelihood_covariance()),
            multivariate_normal(self.mu_right_prior.mean, self.iw_wishart_right.get_maximum_likelihood_covariance()),
            self.phi,
            self.amp_left,
            self.amp_center)

    def old_maximum_a_posteriori(self, x, y, p, mu_left, mu_center, mu_right, theta, phi):
        ret = []
        for x_i, y_i in zip(x, y):
            z = np.array([x, y])
            # TODO: This should be checked
            r_d = self.iw_wishart_right.get_marginal_density(x_i, y_i, mu_right)
            c_d = self.iw_wishart_center.get_marginal_density(x_i, y_i, mu_center)
            l_d = self.iw_wishart_left.get_marginal_density(x_i, y_i, mu_left)
            rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
            ret.append(r_d - 2 * np.cos(4 * (rot @ (np.pi * z))[0] + phi) * c_d + l_d)
        likelihood = np.mean(norm.logpdf(p, loc=np.array(ret), scale=self.data_noise))
        penalization = self.mu_left_prior.logpdf(mu_left) + self.mu_center_prior.logpdf(mu_center) + \
                       self.mu_right_prior.logpdf(mu_right) + self.theta_prior.logpdf(theta) + \
                       self.phi_prior.logpdf(phi)
        return likelihood + penalization

    def maximum_a_posteriori(self, x, y, p, 
                             model: Model, 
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
                               self.mu_right_prior.logpdf(model.gauss_right.mean) + \
                               self.iw_wishart_left.logpdf(model.gauss_left.cov) + \
                               self.iw_wishart_center.logpdf(model.gauss_center.cov) + \
                               self.iw_wishart_right.logpdf(model.gauss_right.cov)
                               #self.phi_prior.logpdf(model.phi) + \
        return sample_likelihood/batch_size + gamma * parameter_likelihood

