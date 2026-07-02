"""
Authors: 
    Vasilisa Usova
    Samuele Tosatto
"""

from core.train_model import BayesianOptimization
from core.bayesian_mixture_model import BayesianModel
from multiprocessing import Process
import numpy as np
from time import time
from scipy.special import logsumexp
from typing import Any

import matplotlib.pyplot as plt


class ProposalPDFUniform:
    """
    Uniform 2D distribution

    """

    def __init__(self, x_left: float, x_right: float, y_bottom: float, y_up: float):
        """
        :param x_left: left boundary (x-axis)
        :param x_right: right boundary (x-axis)
        :param y_bottom: bottom boundary (y-axis)
        :param y_up: top boundary (y-axis)
        """
        self.left = x_left
        self.right = x_right
        self.bottom = y_bottom
        self.up = y_up
        self.max = np.squeeze(self.get_density(0, 0))

    def in_rectangle(self, x, y):
        """
        Checks whether the points belong to a rectangle area, where the distribution is defined

        :param x: phase space coordinates along Re(\beta) (I)
        :type x: array-like
        :param y: phase space coordinates along Im(\beta) (Q)
        :type y: array-like
        :returns: boolean array 
        :rtype: np.ndarray
        """
        return np.where((x <= self.right) & (x >= self.left) & (y <= self.up) & (y >= self.bottom), True, False)

    def square(self):
        """
        Returns the square of a rectangle area, where the distribution is defined

        """
        return (self.right - self.left)*(self.up - self.bottom)

    def get_density(self, xarr, yarr):
        """
        Get the probability density at chosen points

        :param xarr: coordinates along x-axis
        :param yarr: coordinates along y-axis
        :return: probability density at given points
        :rtype: np.ndarray
        """
        if not hasattr(xarr, '__len__'):
            xarr = [[xarr]]
            yarr = [[yarr]]
        zarr = np.where(self.in_rectangle(np.array(xarr), np.array(yarr)), 1/self.square(), 0)
        return zarr

    def sample_coordinates(self, number_of_samples = 1):
        """
        Sample points from the distribution

        :param number_of_samples: number of points to sample
        :type number_of_samples: int
        :returns: list of concatenated sampled x- and y-coordinates
        :rtype: list
        """
        return [np.random.uniform(self.left, self.right, number_of_samples), np.random.uniform(self.bottom, self.up, number_of_samples)]

class Boltzmann:
    """
    Boltzmann distribution for sampling next measurement points

    """
    
    def __init__(self, bootstrappers, x_lin, y_lin, beta = 1/0.005): 
        """
        :param bootstrappers: M = 10 bootstrapped models trained on bootstrapped datasets
        :type bootstrappers: list of Models
        :param x_lin: check
        :type x_lin: np.ndarray
        :param y_lin:check
        :type y_lin: np.ndarray
        :param beta: inverse temperature of Boltzmann distribution
        :type beta: float

        """
        self.bootstrappers = bootstrappers
        self.beta = beta
        self.dx, self.dy = np.mean(np.diff(x_lin)), np.mean(np.diff(y_lin))
        self.X_mesh, self.Y_mesh = np.meshgrid(x_lin, y_lin)
        self.lognorm = logsumexp(self.get_std(self.X_mesh.ravel(), self.Y_mesh.ravel())*self.beta) + np.log(self.dx) + np.log(self.dy)
        self.mesh = self(self.X_mesh.ravel(), self.Y_mesh.ravel())
        self.entropy = self.get_entropy()
        self.max = np.max(self.mesh)
        self.min = np.min(self.mesh)

    def get_std(self, x, y):
        """
        Calculate std across the values of 10 bootstrapped models on points (x, y) in phase space

        :param x: coordinate in phase space along Re[beta] axis
        :type x: array-like
        :param y: coordinate in phase space along Im[beta] axis
        :type y: array-like
        :returns: std between bootstrapped models at phase space coordinates x, y
        :rtype: ndarray
        """
        density = [b.get_density(x, y) for b in self.bootstrappers]
        return np.std(density, axis=0)

    def get_entropy(self):
        """
        Calculate the entropy of the distribution

        :returns: distribution entropy
        :rtype: float
        """
        x, y =  self.X_mesh.ravel(), self.Y_mesh.ravel()
        ans = - np.sum((self.get_std(x, y)*self.beta - self.lognorm) @ self.mesh)*self.dx*self.dy
        return ans

    def __call__(self, x, y):
        '''
        :param x: coordinate in phase space along Re[beta] axis
        :param y: coordinate in phase space along Im[beta] axis
        :returns: the Boltzmann distribution value at given phase space coordinates
        '''
        return np.exp(self.get_std(x, y)*self.beta - self.lognorm)

class Bootstrapping:
    """
    Creates bootstrapped models and datasets and passes the result into Boltzmann class. Using the resulting Boltzmann
    distribution and rejection sampling technique, passes new measurement points to BayesianOptimization in train_model.py

    """

    def __init__(self, bayesian_model: BayesianModel, 
                        batch_size: int, 
                        n_models: int=10, 
                        random_initialization=True, 
                        gamma = 0.2, 
                        initial_beta = 1,
                        amp_imbalance = 0.05, 
                        angle_imbalance = 0.2,
                        entropy_upper_threshold = 2, 
                        entropy_lower_threshold = -2, 
                        with_rejection = False,
                        estimand_func = None):
        """
        :param bayesian_model: Bayesian model of the cat state
        :type bayesian_model: BayesianModel
        :param batch_size: number of points per sampling (measurement) iteration
        :type batch_size: int
        :param random_initialization: if False, use the parameters from the previous step to initialize the
        model. If True, randomly sample parameters from the prior distribution.
        :type random_initialization: bool
        :param gamma: prefactor in front of parameter of the prior, see Model.maximum_a_posteriori
        :type gamma: float
        :param initial_beta: initial inverse temperature for Boltzmann distribution
        :type initial_beta: float
        :param amp_imbalance: amplitude imbalance between the left and the right Gaussian of the cat state
        :type amp_imbalance: float
        :param entropy_upper_threshold: upper threshold for the Boltmann distribution entropy
        :type entropy_upper_threshold: float
        :param entropy_lower_threshold: lower threshold for the Boltmann distribution entropy
        :type entropy_lower_threshold: float
        :param with_rejection: if True, use rejection sampling, otherwise sample from the model distribution
        :type with_rejection: bool
        :param estimand_func: optional function to calculate an estimand from each bootstrapped model
        :type estimand_func: callable or None
        """
        self._n_models = n_models

        self._bo = BayesianOptimization(bayesian_model,
                             init_model=bayesian_model.get_maximum_likelihood_model(),
                             batch_size = batch_size,
                             gamma=gamma,
                             amp_imbalance=amp_imbalance,
                             angle_imbalance = angle_imbalance,
                             summation=True)
        
        self.entropy_upper_threshold = entropy_upper_threshold
        self.entropy_lower_threshold = entropy_lower_threshold
        self.entropies: list[float] = []
        self.batch_size = batch_size
        self.with_rejection = with_rejection
        self.random_initialization = random_initialization
        self.gamma = gamma
        self.x_lin = np.linspace(-4, 4, 401)
        self.y_lin = np.linspace(-4, 4, 401)
        self.X_mesh, self.Y_mesh = np.meshgrid(self.x_lin, self.y_lin)
        self.beta = initial_beta
        self.bootstrappers: list[BayesianModel] = []
        self.estimand_func = estimand_func
        self.bootstrapped_estimates: list[Any] = []

    def get_model_from_one_bayesian_optimizer(self, init_model, rand_x, bootstrappers, bootstrapped_estimates):
        """
        Perform optimization on one bootstrapped Bayesian Model. Add the result to the bootstrappers list.

        :param init_model: bootstrapped model with initialized parameters
        :type init_model: Model
        :param rand_x: randomly sampled (with replacement) indices of points from the dataset of measured points
        :type rand_x: 1D array
        :param bootstrappers: list that contains all bootsrtapped models at the end of maximum a posteriori 
        :type bootstrappers: list or multiprocessing.Manager list
        :param bootstrapped_estimates: calculated values of estimand_func, if applicable
        """
        bo = BayesianOptimization(self._bo.bayesian_model,
                                init_model=init_model,
                                batch_size = self.batch_size,
                                gamma=self.gamma,
                                summation=True)
        bo.X = np.array(self._bo.X)[rand_x].tolist()
        bo.Y = np.array(self._bo.Y)[rand_x].tolist()
        bo.P = np.array(self._bo.P)[rand_x].tolist()
        bo.optimize()
        bootstrappers.append(bo.model)
        if self.estimand_func:
            bootstrapped_estimates.append(self.estimand_func(bo.model))

    def get_mean_std(self): 
        """
        Calculate the mean std between bootstrapped models on default mesh

        """
        density = [b.get_density(self.X_mesh, self.Y_mesh) for b in self.bootstrappers]
        return np.mean(np.std(density, axis = 0))

    def get_integrated_std(self):
        """
        Integrated std between bootstrapped models on default mesh

        """
        density = [b.get_density(self.X_mesh, self.Y_mesh) for b in self.bootstrappers]
        dx = np.mean(np.diff(self.x_lin))
        dy = np.mean(np.diff(self.y_lin))
        return np.sum(np.std(density, axis = 0))*dx*dy

    def rejection_sampling(self, target_pdf):
        """
        Rejection sampling for an arbitrary target distribution. IF the number of sampled
        points is smaller than the batch size, the rest is sampled from the model distribution

        :param target_pdf: target distribution to sample from, in our caase - Boltzmann
        :returns: sampled coordinates along Re(beta) axis, sampled coordinates along Im(beta) axis
        :rtype: (ndarray, ndarray)
        """
        samples_I, samples_Q = [], []
        self.proposal_pdf = ProposalPDFUniform(np.min(self.x_lin), np.max(self.x_lin), np.min(self.y_lin), np.max(self.y_lin))
        c = target_pdf.max/self.proposal_pdf.max
        number_of_samples = int(2e4)
        x, y = self.proposal_pdf.sample_coordinates(number_of_samples)
        pdf_arr = target_pdf(x, y)
        urnd = np.random.uniform(0, 1, number_of_samples)
        u = np.multiply(c*np.squeeze(self.proposal_pdf.get_density([x], [y])), urnd)
        possible_indices = np.argwhere(u <= pdf_arr).ravel()
        samples_I, samples_Q = x[possible_indices][:self.batch_size], y[possible_indices][:self.batch_size]
        x_arr, y_arr = self.sampling_from_distribution(batch_size = self.batch_size - len(samples_I))
        samples_I = np.append(samples_I, x_arr)
        samples_Q = np.append(samples_Q, y_arr)
        #debug plotting
        """ print(len(possible_indices))
        help_I, help_Q = x[possible_indices], y[possible_indices]
        fig, axs = plt.subplots(1, 2, sharey = True, sharex = True, figsize = (4, 2))
        vm = np.log(target_pdf.max)#np.max(c*self.proposal_pdf.get_density(self.X_mesh, self.Y_mesh))
        vm_min = np.log(target_pdf.min)
        pcm = axs[0].pcolormesh(self.X_mesh, self.Y_mesh, np.log(target_pdf(self.X_mesh, self.Y_mesh)), vmin = vm_min, vmax = vm)
        axs[0].set_aspect('equal')
        #pcm = axs[1].pcolormesh(self.X_mesh, self.Y_mesh, np.log(c*self.proposal_pdf.get_density(self.X_mesh, self.Y_mesh)), vmin = 0, vmax = vm)
        axs[1].set_aspect('equal')
        axs[1].scatter(help_I, help_Q, color='r', marker='x', s = 0.2)
        cbar = fig.colorbar(pcm, ax=axs, shrink=0.6) 
        plt.show()   """
        return samples_I, samples_Q
    
    def optimal_sampling(self, **kwargs):
        batch_size = kwargs['batch_size'] if 'batch_size' in kwargs.keys() else self.batch_size
        sampler = WignerSampler(int(batch_size), mode = 'abs')
        sampled_x, sampled_y = sampler.sample()
        return sampled_x, sampled_y

    def sampling_from_distribution(self, **kwargs):
        """
        Sampling from the Model

        """
        batch_size = kwargs['batch_size'] if 'batch_size' in kwargs.keys() else self.batch_size
        if batch_size == 0:
            return [], []
        x, y = self.get_measurement(number_of_samples = batch_size*3) 
        possible_indices = np.argwhere((np.abs(x) <= np.max(self.x_lin)) & (np.abs(y) <= np.max(self.y_lin))).ravel()
        return x[possible_indices][:batch_size], y[possible_indices][:batch_size]

    def get_bootstrapping_measurement(self, parallelize = False, 
                                      bootstrappers = None, 
                                      bootstrapped_estimates = None):
        """
        Get the next batch of measurements points

        :param parallelize: if True, optimize bootstrapped models in parallel
        :type parallelize: bool
        :param bootstrappers: list or ManagerList-- check
        :type bootstrappers: list or multiprocessing.Manager list
        :param bootstrapped_estimates: list of calculated estimand values, if applicable
        :type bootstrapped_estimates: list
        :return: (Re[beta] for next measurement points, Im[beta] for next measurement points,
                 entropy of the target distribution, mean std across bootstrapped models, integrated std) 
        """
        t1 = time()
        n_points = len(self._bo.X)
        if parallelize:
            jobs = []
            for idx in range(self._n_models):
                rand_x = np.random.choice(range(n_points), size=n_points, replace=True)
                init_model = self._bo.bayesian_model.sample_model() if self.random_initialization else self._bo.model
                job = Process(target = self.get_model_from_one_bayesian_optimizer, args = (init_model, rand_x, bootstrappers, bootstrapped_estimates))
                jobs.append(job)
                job.start()
            self.optimize()
            for job in jobs:
                job.join()
                job.close()  
            self.bootstrappers = list(bootstrappers)
        else:
            self.bootstrappers = []
            for idx in range(self._n_models):
                rand_x = np.random.choice(range(n_points), size=n_points, replace=True)
                self.get_model_from_one_bayesian_optimizer(init_model, rand_x, self.bootstrappers, bootstrapped_estimates)
        t2 = time()
        if self.with_rejection:    
            target_pdf = Boltzmann(self.bootstrappers, self.x_lin, self.y_lin, self.beta)
            while (target_pdf.entropy > self.entropy_upper_threshold) or (target_pdf.entropy < self.entropy_lower_threshold):
                if target_pdf.entropy < self.entropy_lower_threshold:
                    self.beta /= 2
                else:
                    self.beta *= 1.5
                target_pdf = Boltzmann(self.bootstrappers, self.x_lin, self.y_lin, self.beta)
            self.entropies.append(target_pdf.entropy)
            x_opt, y_opt = self.rejection_sampling(target_pdf)
        else:
            x_opt, y_opt = self.sampling_from_distribution()
            #x_opt, y_opt = self.optimal_sampling()
        t3 = time()
        bootstr_time = t2 - t1
        rej_time = t3 - t2
        if self.with_rejection:
            return x_opt, y_opt, target_pdf.entropy, \
                    self.get_mean_std(), self.get_integrated_std(), \
                    bootstr_time, rej_time
        else:
            return x_opt, y_opt, None, \
                self.get_mean_std(), self.get_integrated_std(), \
                bootstr_time, rej_time
        

    def get_measurement(self, number_of_samples = 1):
        """
        Sample measurement from the Bayesian model

        """
        return self._bo.get_measurement(number_of_samples = number_of_samples)

    def notify(self, x, y, p):
        """
        Save (notify) the BayesianOptimization instanse with the new data

        """
        self._bo.notify(x, y, p)

    def optimize(self):
        """
        Run the Bayesian optimization
        
        """
        return self._bo.optimize()