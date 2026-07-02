""" 
Author: 
    Vasilisa Usova

"""

from core.bootstrapping import ProposalPDFUniform
from core.bayesian_mixture_model import Model
from scipy.stats import multivariate_normal
import numpy as np


def rejection_sampling(proposal_pdf, target_pdf, number_of_samples):
    x, y = proposal_pdf.sample_coordinates(number_of_samples*100)
    pdf_arr = target_pdf(x, y)
    c = np.max(pdf_arr)/proposal_pdf.max
    urnd = np.random.uniform(0, 1, number_of_samples*100)
    u = np.multiply(c*np.squeeze(proposal_pdf.get_density([x], [y])), urnd)
    possible_indices = np.argwhere(u <= pdf_arr).ravel()
    samples_I, samples_Q = x[possible_indices][:number_of_samples], y[possible_indices][:number_of_samples]
    return samples_I, samples_Q

class WignerSampler():
    """
    Optimal sampling. Supports two modes:
    1. p1 \propto W^2, for the case when number of measurements (e. g. averages) N >> 1 per point
    2. p2 \propto |W|, for the case when there is N = 1 measurement per point (e. g. no averaging)

    """
    def __init__(self, number_of_samples, mode = 'squared', phi = 0, alpha = 3, ideal_cat_model = None):
        self.number_of_samples = int(number_of_samples)
        self.mode = mode
        self.phi = phi
        self.alpha = alpha
        self.x_lin = np.linspace(-5, 5, 1001)
        self.y_lin = np.linspace(-5, 5, 1001)
        self.ideal_cat = ideal_cat_model if ideal_cat_model else self.initialise_ideal_cat_model(self.alpha, self.phi)
        if self.mode == 'squared':
            self.normalisation = 1/np.pi
        elif self.mode == 'squared_not_ideal':
            self.normalisation = np.sum(self.ideal_cat.get_density(*np.meshgrid(self.x_lin, self.y_lin))**2)* \
                                        np.mean(np.diff(self.x_lin))*np.mean(np.diff(self.y_lin))
            #self.normalisation = 1/np.pi
        elif self.mode == 'abs':
            self.normalisation = np.sum(np.abs(self.ideal_cat.get_density(*np.meshgrid(self.x_lin, self.y_lin))))* \
                                        np.mean(np.diff(self.x_lin))*np.mean(np.diff(self.y_lin))  
            #self.normalisation = 1.6336972079252965 
        else:
            raise Exception('Not implemented')


    def target_pdf(self, x, y):
        """
        Target distribution pdf (W^2 or |W|)
        """
        density = self.ideal_cat.get_density(x, y)/1 #normalised! for ideal
        if self.mode == 'squared' or self.mode == 'squared_not_ideal':
            return density**2/self.normalisation
            return density**2*np.pi #/normalisation
        elif self.mode == 'abs':
            return np.abs(density)/self.normalisation
            return np.abs(density)/1.6336972079252965 #/normalisation
        else:
            raise Exception('Not implemented')

    @staticmethod
    def initialise_ideal_cat_model(alpha, phi):
        sigma_x, sigma_y = 0.5, 0.5
        gauss_left =  multivariate_normal(mean=np.array([-alpha, 0]), cov=np.diag([sigma_x**2, sigma_y**2]))
        gauss_right =  multivariate_normal(mean=np.array([alpha, 0]), cov=np.diag([sigma_x**2, sigma_y**2]))
        gauss_center =  multivariate_normal(mean=np.array([0, 0]), cov=np.diag([sigma_x**2, sigma_y**2]))
        return Model(gauss_left, gauss_center, gauss_right, phi, 0.5, 0.5)

    def sample(self):
        """
        Sample phase space coordinates
        """
        if self.mode == 'gaussians': 
            return self.ideal_cat.sample_coordinates(number_of_samples = self.number_of_samples)
        else:
            self.proposal_pdf = ProposalPDFUniform(np.min(self.x_lin), np.max(self.x_lin), np.min(self.y_lin), np.max(self.y_lin))
            return rejection_sampling(self.proposal_pdf, self.target_pdf, self.number_of_samples)

    def estimate_fidelity_and_variance(self, x, y, W_meas):
        """
        Estimate fidelity and its variance from sampled points.

        :param x: sampled I-coordinates (or meshgrid array)
        :param y: sampled Q-coordinates (or meshgrid array)
        :param W_meas: measured Wigner values at (x, y)
        :returns: tuple (F, var_F) where F is estimated fidelity and var_F its variance
        """
        N = np.multiply(*np.shape(x)) if len(np.shape(x)) > 1 else len(x)
        F = np.pi/N*np.sum(self.ideal_cat.get_density(x, y)*W_meas/self.target_pdf(x, y))
        #xmesh, ymesh = np.meshgrid(self.x_lin, self.y_lin)
        var_F = 1/N*np.sum((np.pi*self.ideal_cat.get_density(x, y)*W_meas/self.target_pdf(x, y) - F)**2)# - F**2
        #var_F = 1/len(x)*np.sum((np.pi*self.ideal_cat.get_density(x, y)*W_meas - F)**2/self.target_pdf(x, y))
        return F, var_F