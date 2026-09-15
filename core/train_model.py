"""
Authors: 
    Samuele Tosatto
    Vasilisa Usova
"""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import multivariate_normal
from matplotlib import pyplot as plt
from typing import Any
from core.bayesian_mixture_model import BayesianModel, Model
from core.squeezed_bayesian_model import BayesianSqueezedStateModel, SqueezedStateModel
from core.gkp_state_model import BayesianGKPStateModel, GKPStateModel

eps = 1e-3
P = 0.8076032


class BayesianOptimization:
    """
    Train the Bayesain model based on the measured data

    """

    def __init__(self, bayesian_model: BayesianModel, 
                 init_model: Model, 
                 batch_size: int, 
                 gamma = 1., 
                 summation = False, 
                 amp_imbalance = 0.1):
        """
        :param bayesian_model: Bayesian model, that contains information about priori distributions
        :type bayesian_model: BayesianModel
        :param init_model: parametrized Wigner function model, used as initial guess
        :type init_model: Model
        :param batch_size: number of samples per batch
        :type batch_size: int
        :param gamma:coefficient weighting the prior relative to the likelihood
        :type regularization: float
        :param summation: if True, use the sum of log-likelihoods; otherwise use the mean
        :param amp_imbalance: allowed imbalance in amplitude between left and right Gaussians
        :type amp_imbalance: float
        """
        self.bayesian_model = bayesian_model
        self.model = init_model
        self.parameters = init_model.get_parameters()

        self.gamma = gamma
        self.summation = summation
        self.amp_imbalance = amp_imbalance
        self.batch_size = batch_size
        self.X_bounds = (-5, 5)
        self.Y_bounds = (-5, 5)

        self.X: list[float] = []
        self.Y: list[float] = []
        self.P: list[float] = []

    def check_bounds(self, params_to_check, bounds):
        """
        Check that initial parameter guess is not at the boundary,
        otherwise scipy.optimize would stuck at the boundary
        during the optimization
        :param params_to_check: model parameters
        :type params_to_check: array-like
        :param bounds: list of bounds for each parameter
        :type bounds: list of 2-element sets (min, max)
        :returns: checked parameters
        """
        tolerance = 1e-2
        eb = 1e-1
        for i in range(len(params_to_check)):
            if (params_to_check[i] <= bounds[i][0] + tolerance): 
                params_to_check[i] = bounds[i][0] + eb*(bounds[i][1] - bounds[i][0]) 
            elif (params_to_check[i] >= bounds[i][1] - tolerance):
                params_to_check[i] = bounds[i][1] - eb*(bounds[i][1] - bounds[i][0]) 
        return params_to_check

    def optimize(self):
        """
        Run optimization, given prior distributions from Bayesian model and initial model guess.
        :returns: optimized model parameters
        
        """
        
        init_parameters = self.parameters
        if isinstance(self.bayesian_model, BayesianModel):
            bnds = [self.X_bounds, self.Y_bounds] + [(0.25, 1), (0.25, 1), (-np.pi/2 - eps, np.pi/2 + eps)] + \
                    [self.X_bounds, self.Y_bounds] + [(0.25, 1), (0.25, 1), (-np.pi/2 - eps, np.pi/2 + eps)]*2 + \
                    [(-np.inf, np.inf), #(-np.pi - eps, np.pi + eps), #[( - eps, np.pi + eps), 
                    (0.5 - self.amp_imbalance - eps, 0.5 + self.amp_imbalance + eps), 
                    (0.1, 0.5 + eps)]
            init_parameters = self.check_bounds(init_parameters, bnds)
            optimum = minimize(lambda x: self.get_loss(x), init_parameters, bounds = bnds)
            self.model = Model.get_from_parameters(optimum.x)
        elif isinstance(self.bayesian_model, BayesianSqueezedStateModel):
            bnds = [self.X_bounds, self.Y_bounds, (0.25, 1), (-np.inf, np.inf)]#, (0.2, 1 + eps)] # python def - half purity
            init_parameters = self.check_bounds(init_parameters, bnds)
            optimum = minimize(lambda x: self.get_loss(x), init_parameters, bounds = bnds)
            self.model = SqueezedStateModel.get_from_parameters(optimum.x)
        elif isinstance(self.bayesian_model, BayesianGKPStateModel):
            bnds = [(1e-2, np.sqrt(np.pi)/2), (0.25, 30), 
                    self.X_bounds, self.Y_bounds, (-np.inf, np.inf), (eps, np.inf)]#, (0.2, 1 + eps)] # python def - half purity
            init_parameters = self.check_bounds(init_parameters, bnds)
            optimum = minimize(lambda x: self.get_loss(x), init_parameters, bounds = bnds)
            self.model = GKPStateModel.get_from_parameters(optimum.x)
        #else:
        #    optimum = minimize(lambda x: self.get_loss(x), init_parameters, method = 'powell')
        else: 
            raise Exception('This type of Model is not defined')
        self.parameters = optimum.x

    def get_loss(self, parameters):
        """
        Loss for the Bayesian Model optimization

        :param parameters: model parameters
        :type parameters: array-like
        :returns: MAP loss
        :rtype: float

        """
        if isinstance(self.bayesian_model, BayesianModel):
            model = Model.get_from_parameters(parameters)
        elif isinstance(self.bayesian_model, BayesianSqueezedStateModel):
            model = SqueezedStateModel.get_from_parameters(parameters)
        elif isinstance(self.bayesian_model, BayesianGKPStateModel):
            model = GKPStateModel.get_from_parameters(parameters)
        ans= - self.bayesian_model.maximum_a_posteriori(np.array(self.X), np.array(self.Y), np.array(self.P),
                                                            model, self.batch_size,
                                                            gamma=self.gamma,
                                                            summation=self.summation)
        return ans
    
    def notify(self, x, y, p):
        """
        Save the new measured data 

        :param x: phase space coordinate along Re(\beta) (I)
        :type x: float
        :param y: phase space coordinate along Im(\beta) (Q)
        :type y: float
        :param p: Wigner values measured at phase space coordinates (x, y)
        :type p: float

        """
        self.X.append(x)
        self.Y.append(y)
        self.P.append(p)

    def get_measurement(self, number_of_samples = 1):
        """
        Sample the new measurement point from the Model

        :param number_of_samples: number of points to sample
        :type number_of_samples: int
        :returns: sampled coordinates in phase space
        :rtype: np.ndarray
        """
        return self.model.sample_coordinates(number_of_samples = number_of_samples)

    def plot_marginal_density(self, ax, x_lim=4, y_lim=4, resolution=100):
        x = np.linspace(-x_lim, x_lim, resolution)
        y = np.linspace(-y_lim, y_lim, resolution)
        X, Y = np.meshgrid(x, y)
        model = Model(multivariate_normal(self.mu_left, self.cov_left),
                      multivariate_normal(self.mu_center, self.cov_center),
                      multivariate_normal(self.mu_right, self.cov_right),
                      self.theta[0], self.phi[0], self.amp_left[0])
        Z = model.get_density(X, Y)
        ax.contourf(X, Y, Z, levels=100, cmap='RdBu_r')
        # set colorbar
        cbar = plt.colorbar(ax.contourf(X, Y, Z, levels=100, cmap='RdBu_r'))
        cbar.set_label('Marginal Density')
   
