import numpy as np
import scipy.linalg
from scipy.stats import multivariate_normal, norm, invwishart, wishart
from scipy.special import multigammaln
from scipy.optimize import minimize
from matplotlib import pyplot as plt
#from core.bayesian_mixture_model import cov_from_sigma_parametrisation, cov_in_sigma_parametrisation

damped_inversion = 1E-7
dimensions = 2
offset = 2

class ParametrizedInverseWishart:
    """
    Class for the parametrized inverse wishart distribution. https://en.wikipedia.org/wiki/Inverse-Wishart_distribution
    """

    def __init__(self, parameters):
        # parameters: belief, square root of scale matrix raveled
        self.parameters = parameters
        self.df = dimensions - 1 + offset + np.abs(parameters[0])  # Degrees of freedom
        M = np.reshape(parameters[1:], (dimensions, dimensions))
        self.scale = M @ M.T + np.eye(dimensions) * damped_inversion  # Scale matrix
        self.invwishart = invwishart(df=self.df, scale=self.scale)

    def __call__(self, *args, **kwargs):
        pass

    @staticmethod
    def get_from_mean_covariance(covariance, belief):
        """
        Construct parameters from a covariance matrix using the inverse Wishart mean.

        :param covariance: mean covariance matrix
        :type covariance: np.ndarray
        :param belief: belief strength for the inverse Wishart prior
        :type belief: float
        :returns: parameter vector encoding the prior distribution
        :rtype: np.ndarray
        """
        # TODO: get from maximum likelihood variance
        scale = belief * covariance
        df = dimensions - 1 + offset + belief
        return ParametrizedInverseWishart.get_parameters(scale, df)

    @staticmethod
    def get_from_maximum_likelihood_covariance(covariance, belief):
        """
        Construct parameters from a covariance matrix using the inverse Wishart mode.

        :param covariance: mode covariance matrix
        :type covariance: np.ndarray
        :param belief: belief strength for the inverse Wishart prior
        :type belief: float
        :returns: parameter vector encoding the prior distribution
        :rtype: np.ndarray
        """
        df = dimensions - 1 + offset + belief
        mode = df + dimensions + 1
        scale = mode * covariance
        return ParametrizedInverseWishart.get_parameters(scale, df)

    @staticmethod
    def get_parameters(scale, df):
        """
        Convert an inverse Wishart scale matrix and degrees of freedom into parameter form.

        :param scale: inverse Wishart scale matrix
        :type scale: np.ndarray
        :param df: degrees of freedom
        :type df: float
        :returns: flattened parameter vector
        :rtype: np.ndarray
        """
        # returns belief and square root of scale matrix
        scale_root = scipy.linalg.sqrtm(scale + np.eye(2) * damped_inversion)
        return np.array([df - dimensions + 1 - offset] + np.ravel(scale_root).tolist())

    def logpdf(self, xarr):
        """
        Compute the log-density of one or more covariance matrices.

        :param xarr: covariance matrix or collection of covariance matrices
        :type xarr: np.ndarray
        :returns: log probability densities
        :rtype: np.ndarray
        """
        # Accepts an array of covariance 2x2 matrices
        if len(np.shape(xarr)) == 2:
            xarr = [xarr]
        elif len(np.shape(xarr)) > 3:
            raise Exception
        return np.array([self.invwishart.logpdf(x) for x in xarr])

    def pdf(self, xarr):
        """
        Compute the density of one or more covariance matrices.

        :param xarr: covariance matrix or collection of covariance matrices
        :type xarr: np.ndarray
        :returns: probability densities
        :rtype: np.ndarray
        """
        # Accepts an array of covariance 2x2 matrices
        if len(np.shape(xarr)) == 2:
            xarr = [xarr]
        elif len(np.shape(xarr)) > 3:
            raise Exception
        return np.array([self.invwishart.pdf(x) for x in xarr])
    
    def __str__(self):
        return f"Scale: {self.scale}, df: {self.df}"

    def get_mean_covariance(self):
        """
        Return the mean covariance implied by the inverse Wishart prior.

        :returns: mean covariance matrix
        :rtype: np.ndarray
        """
        return self.scale/(self.df - dimensions + 1 - offset)

    def get_maximum_likelihood_covariance(self):
        """
        Return the mode covariance of the inverse Wishart prior.

        :returns: maximum likelihood covariance matrix
        :rtype: np.ndarray
        """
        return self.scale / (self.df + dimensions + 1)  
        # See mode of inverse wishart distribution
        # https://en.wikipedia.org/wiki/Inverse-Wishart_distribution

    def get_entropy(self):
        pass

    def get_gaussian(self, mu=np.zeros(2)):
        """
        Sample a Gaussian distribution from the inverse Wishart prior.

        :param mu: mean vector for the sampled Gaussian
        :type mu: np.ndarray
        :returns: a frozen multivariate normal distribution with sampled covariance
        :rtype: scipy.stats._multivariate.multivariate_normal_frozen
        """
        #w = invwishart(df=self.df, scale=self.scale)
        ground_truth_precision = self.invwishart.rvs()
        if np.linalg.matrix_rank(ground_truth_precision) != 2:
            print("Rank is not 2")
        mn = multivariate_normal(mean=mu, cov=ground_truth_precision)
        return mn

    def updated_distribution(self, xvec, mu = np.zeros(2)):
        #z = np.array([x, y]) - mu
        z = xvec - mu
        n = len(xvec)
        A = z.T @ z
        #print(np.shape(xvec), np.shape(mu))
        #print(np.shape(z), np.shape(A))
        return ParametrizedInverseWishart(ParametrizedInverseWishart.get_parameters(self.scale + A, self.df + n))


    def plot_gaussian(self, mu=np.zeros(2), x_min=-4, x_max=4, y_min=-4, y_max=4, resolution=100):
        mn = self.get_gaussian(mu)
        x, y = np.mgrid[x_min:x_max:(x_max - x_min) / resolution, y_min:y_max:(y_max - y_min) / resolution]
        pos = np.dstack((x, y))
        z = mn.pdf(pos)
        plt.contourf(x, y, z, cmap='viridis')
        plt.xlabel('X-axis')
        plt.ylabel('Y-axis')
        plt.title('Gaussian')
        plt.colorbar()
        plt.show()

    def get_marginal_density(self, x, y, mu=np.zeros(2)):
        """
        Returns the marginal density of the distribution at the given point.
        """
        v = self.df
        z = np.array([x, y]) - mu
        p = z.shape[0]
        A = np.outer(z, z)
        Psi = self.scale

        numerator = np.log(np.linalg.det(Psi)) * (v / 2) + multigammaln((v + 1) / 2, p)
        denominator = np.log(np.pi) * (p / 2) + np.log(np.linalg.det(Psi + A)) * ((v + 1) / 2) + multigammaln(v / 2, p)

        return np.exp(numerator - denominator)

    def get_mesh_marginal_density(self, x, y, mu=np.zeros(2)):
        z = np.zeros_like(x)
        for i in range(x.shape[0]):
            for j in range(y.shape[0]):
                z[i, j] = self.get_marginal_density(x[i, j], y[i, j], mu)
        return z

    def plot_marginal_density(self, mu=np.zeros(2), x_min=-4, x_max=4, y_min=-4, y_max=4, resolution=100):
        """
        Plot the marginal density surface of the inverse Wishart prior.

        :param mu: mean vector used for centering the density
        :type mu: np.ndarray
        :param x_min: left boundary of the plot
        :type x_min: float
        :param x_max: right boundary of the plot
        :type x_max: float
        :param y_min: bottom boundary of the plot
        :type y_min: float
        :param y_max: top boundary of the plot
        :type y_max: float
        :param resolution: number of grid points per axis
        :type resolution: int
        """
        x, y = np.mgrid[x_min:x_max:(x_max - x_min) / resolution, y_min:y_max:(y_max - y_min) / resolution]
        z = np.zeros_like(x)
        for i in range(x.shape[0]):
            for j in range(y.shape[0]):
                z[i, j] = self.get_marginal_density(x[i, j], y[i, j], mu)
        plt.contourf(x, y, z, cmap='viridis')
        plt.xlabel('X-axis')
        plt.ylabel('Y-axis')
        plt.title('Marginal Density')
        plt.colorbar()
        plt.show()

