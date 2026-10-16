from scipy.special import logsumexp
from scipy.stats import multivariate_normal, norm
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
from core.bayesian_mixture_model import R
from core.gkp_state_model_v2 import GKPStateModel

def rejection_sampling(proposal_pdf, target_pdf, number_of_samples):
    """
    Sample from a target density using rejection sampling.

    The proposal is a uniform 2D distribution; a point is accepted when its
    target density is at least as large as a uniform proposal threshold. This is a
    simple reference implementation for comparison with the adaptive sparse
    sampler used in the bootstrapping workflow.

    :param proposal_pdf: proposal distribution used to generate candidate points
    :type proposal_pdf: ProposalPDFUniform
    :param target_pdf: target density evaluated at sample coordinates
    :type target_pdf: callable
    :param number_of_samples: number of samples to return
    :type number_of_samples: int
    :returns: accepted samples along the x and y coordinates
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    x, y = proposal_pdf.sample_coordinates(number_of_samples * 100)
    pdf_arr = target_pdf(x, y)
    c = np.max(pdf_arr)/proposal_pdf.max
    urnd = np.random.uniform(0, 1, number_of_samples*100)
    u = np.multiply(c*np.squeeze(proposal_pdf.get_density([x], [y])), urnd)
    possible_indices = np.argwhere(u <= pdf_arr).ravel()
    samples_I, samples_Q = x[possible_indices][:number_of_samples], y[possible_indices][:number_of_samples]
    return samples_I, samples_Q

def cell_probe(pdf, lo, hi):
    """
    Estimate the maximum of a density inside each cell.

    This is a heuristic bound used for adaptive refinement; it is not a proof of
    the true maximum, which is why the overall proposal includes a safety factor
    and checks for violations.

    :param pdf: density function evaluated as ``pdf(x, y)``
    :type pdf: callable
    :param lo: lower-left corners of each cell, shape ``(n_cells, 2)``
    :type lo: np.ndarray
    :param hi: upper-right corners of each cell, shape ``(n_cells, 2)``
    :type hi: np.ndarray
    :returns: maximum value of ``pdf`` estimated on a 5x5 lattice inside each cell
    :rtype: np.ndarray
    """
    t = np.array([0.0, 0.25, 0.5, 0.75, 1.0])               
    vals = np.empty((len(lo), len(t)**2))
    k = 0
    for a in t:
        for b in t:
            P = lo + (hi - lo) * np.array([a, b])   
            vals[:, k] = pdf(P[:, 0], P[:, 1])
            k += 1
    return vals.max(axis=1)

def build_sparse_proposal(pdf, lo, hi, n0=9, max_depth=5, mass_tol=5e-2, safety=1.5): # n0=9, max_depth=8, mass_tol=5e-2, safety=2.0
    """
    Create the adaptive sparse proposal grid.

    The domain is initially partitioned into an ``n0 x n0`` grid, then refined
    adaptively by splitting cells whose estimated mass is large relative to the
    total mass. This keeps the grid coarse in low-density regions and fine near
    peaks.

    :param pdf: target density function evaluated as ``pdf(x, y)``
    :type pdf: callable
    :param lo: lower-left corner of the overall domain, e.g. ``(-12, -12)``
    :type lo: tuple
    :param hi: upper-right corner of the overall domain, e.g. ``(12, 12)``
    :type hi: tuple
    :param n0: initial number of cells along each axis
    :type n0: int
    :param max_depth: maximum number of times a cell may be split into four children
    :type max_depth: int
    :param mass_tol: split threshold as a fraction of the approximate total mass
    :type mass_tol: float
    :param safety: multiplicative safety factor applied to cell heights
    :type safety: float
    :returns: lower-left corners, upper-right corners, and cell heights of the proposal
    :rtype: tuple[np.ndarray, np.ndarray, np.ndarray]
    """
    # --- initial uniform n0 x n0 grid -------------------------------------
    xs = np.linspace(lo[0], hi[0], n0 + 1)
    ys = np.linspace(lo[1], hi[1], n0 + 1)
    X0, Y0 = np.meshgrid(xs[:-1], ys[:-1], indexing="ij")   # lower-left corners
    X1, Y1 = np.meshgrid(xs[1:], ys[1:], indexing="ij")     # upper-right corners
    clo = np.c_[X0.ravel(), Y0.ravel()]
    chi = np.c_[X1.ravel(), Y1.ravel()]
 
    # Cells that are "finished" (will not be split any further) are collected here.
    done_lo, done_hi, done_h = [], [], []
    done_mass = 0.0
 
    # --- refinement loop: one pass = one level of splitting ----------------
    for depth in range(max_depth + 1):
        h = cell_probe(pdf, clo, chi)                        # bound on p in each current cell
        mass = h * np.prod(chi - clo, axis=1)         # bound on probability mass per cell
        total = done_mass + mass.sum()                # rough total mass of the whole density
 
        # Split a cell only if it holds a non-negligible share of the mass.
        # Empty regions therefore stay coarse, which keeps the cell count small.
        split = (mass > mass_tol * total) & (depth < max_depth)
 
        # Cells we do not split are finished: store them.
        keep = ~split
        done_lo.append(clo[keep]); done_hi.append(chi[keep]); done_h.append(h[keep])
        done_mass += mass[keep].sum()
        if not split.any():
            break
 
        # Split every selected cell into 4 children (lower-left, lower-right,
        # upper-left, upper-right) around its midpoint m.
        l, u = clo[split], chi[split]
        m = 0.5 * (l + u)
        clo = np.concatenate([l,
                              np.c_[m[:, 0], l[:, 1]],
                              np.c_[l[:, 0], m[:, 1]],
                              m])
        chi = np.concatenate([m,
                              np.c_[u[:, 0], m[:, 1]],
                              np.c_[m[:, 0], u[:, 1]],
                              u])
 
    L = np.concatenate(done_lo)
    U = np.concatenate(done_hi)
    H = np.concatenate(done_h) * safety               
    return L, U, H

def get_transformed_coords(x, y, theta, mu):
    """
    Rotate and translate a coordinate grid into the adapted frame.

    :param x: original x-coordinate grid
    :type x: np.ndarray
    :param y: original y-coordinate grid
    :type y: np.ndarray
    :param theta: rotation angle in radians
    :type theta: float
    :param mu: translation vector added after rotation
    :type mu: array-like
    :returns: rotated and translated coordinates matching the input shape
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    coords = np.stack([x.ravel(), y.ravel()], axis=1)
    corr_coords = coords @ R(theta) + mu
    return corr_coords[:, 0].reshape(x.shape), corr_coords[:, 1].reshape(y.shape)


def rotated_density(pdf, theta, mu):
    """
    Wrap a target density so it is evaluated in a rotated coordinate frame.

    :param pdf: density evaluated as ``pdf(x, y)``
    :type pdf: callable
    :param theta: rotation angle in radians
    :type theta: float
    :param mu: translation vector added after rotation
    :type mu: array-like
    :returns: wrapped density function in the rotated frame
    :rtype: callable
    """
    def pdf_rot_func(x, y):
        return pdf(*get_transformed_coords(x, y, theta, mu))
    return pdf_rot_func

def sparse_regection_sampling(target_pdf, L, U, H, number_of_samples):
    """
    Sample from a density using a sparse rectangular rejection proposal.

    The algorithm first selects a proposal cell according to the total weight of
    its cell height times area, then draws a uniform point inside that cell and
    accepts it with probability ``p(x) / H_cell``.

    :param target_pdf: target density function evaluated as ``target_pdf(x, y)``
    :type target_pdf: callable
    :param L: lower-left corners of the proposal cells
    :type L: np.ndarray
    :param U: upper-right corners of the proposal cells
    :type U: np.ndarray
    :param H: per-cell ceiling heights used for rejection sampling
    :type H: np.ndarray
    :param number_of_samples: number of accepted samples to return
    :type number_of_samples: int
    :returns: accepted x and y coordinates from the target distribution
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    if number_of_samples <= 0:
        return np.array([]), np.array([])

    # Probability of choosing each cell = (height * area) / sum over all cells.
    cell_area = np.prod(U - L, axis=1)
    w = H * cell_area
    cdf = np.cumsum(w)
    cdf /= cdf[-1]

    violations = 0
    rng = np.random.default_rng()
    batch = number_of_samples*10
    # 1) choose cells: inverse-CDF trick - uniform number -> index via binary search
    idx = np.searchsorted(cdf, rng.random(batch))
    # 2) choose a uniform point inside each chosen cell
    points = L[idx] + (U[idx] - L[idx]) * rng.random((batch, 2))
    # 3) rejection step: accept with probability p(x) / (cell height)
    ratio = np.asarray(target_pdf(points[:, 0], points[:, 1]), dtype=float) / H[idx]
    violations = int((ratio > 1).sum())          # ratio > 1 would mean a broken bound
    accepted = rng.random(batch) < ratio
    got = accepted.sum()
    tried = batch
    points = points[accepted]
    """print('Sampling statistics', got, got/tried, violations)

    verts = np.stack([np.c_[L[:, 0], L[:, 1]],
                              np.c_[U[:, 0], L[:, 1]],
                              np.c_[U[:, 0], U[:, 1]],
                              np.c_[L[:, 0], U[:, 1]]], axis=1)
    x_lin = np.linspace(-2*np.sqrt(np.pi), 2*np.sqrt(np.pi), 201) #np.linspace(-4, 4, 401)
    y_lin = np.linspace(-2*np.sqrt(np.pi), 2*np.sqrt(np.pi), 201) #np.linspace(-4, 4, 401)
    X_mesh, Y_mesh = np.meshgrid(x_lin, y_lin)
    fig, axs = plt.subplots(1, 2, sharey = True, sharex = True, figsize = (4, 2))
    pcm = axs[0].pcolormesh(X_mesh, Y_mesh, np.log(target_pdf(X_mesh, Y_mesh)))
    axs[0].add_collection(PolyCollection(verts, facecolors="none", edgecolors="white",
                                    linewidths=0.5, alpha=1.0))
    axs[0].set_aspect('equal')
    pc_b = PolyCollection(verts, array=H, cmap="viridis",
                        norm=LogNorm(vmin=H.max() * 1e-6, vmax=H.max(), clip=True),
                        edgecolors="none")
    axs[1].add_collection(pc_b)
    axs[1].scatter(points[:, 0], points[:, 1], s=2, c="crimson", alpha=0.5)
    axs[1].set_title("proposal height per cell (log scale, top 6 decades)")
    #fig.colorbar(pc_b, ax=axs[1])
    axs[1].set_aspect('equal')
    cbar = fig.colorbar(pcm, ax=axs, shrink=0.6) 
    plt.show()"""

    return points[:, 0][:number_of_samples], points[:, 1][:number_of_samples]
 


class ProposalPDFUniform:
    """
    Uniform 2D distribution over a rectangular domain.

    :param x_left: left boundary along the x-axis
    :type x_left: float
    :param x_right: right boundary along the x-axis
    :type x_right: float
    :param y_bottom: lower boundary along the y-axis
    :type y_bottom: float
    :param y_up: upper boundary along the y-axis
    :type y_up: float
    """

    def __init__(self, x_left: float, x_right: float, y_bottom: float, y_up: float):
        """
        Initialize a uniform proposal distribution on a rectangle.

        :param x_left: left boundary along the x-axis
        :type x_left: float
        :param x_right: right boundary along the x-axis
        :type x_right: float
        :param y_bottom: lower boundary along the y-axis
        :type y_bottom: float
        :param y_up: upper boundary along the y-axis
        :type y_up: float
        """
        self.left = x_left
        self.right = x_right
        self.bottom = y_bottom
        self.up = y_up
        self.max = np.squeeze(self.get_density(0, 0))

    def in_rectangle(self, x, y):
        """
        Check whether points lie within the rectangular domain.

        :param x: x coordinates to test
        :type x: array-like
        :param y: y coordinates to test
        :type y: array-like
        :returns: boolean mask indicating whether each point lies inside the rectangle
        :rtype: np.ndarray
        """
        return np.where((x <= self.right) & (x >= self.left) & (y <= self.up) & (y >= self.bottom), True, False)

    def square(self):
        """
        Return the area of the rectangular support.

        :returns: area of the rectangle
        :rtype: float
        """
        return (self.right - self.left)*(self.up - self.bottom)

    def get_density(self, xarr, yarr):
        """
        Get the probability density at the specified points.

        :param xarr: x coordinates
        :type xarr: array-like
        :param yarr: y coordinates
        :type yarr: array-like
        :returns: value of the uniform density at each point, or zero outside the rectangle
        :rtype: np.ndarray
        """
        if not hasattr(xarr, '__len__'):
            xarr = [[xarr]]
            yarr = [[yarr]]
        zarr = np.where(self.in_rectangle(np.array(xarr), np.array(yarr)), 1/self.square(), 0)
        return zarr

    def sample_coordinates(self, number_of_samples = 1):
        """
        Sample coordinates uniformly from the rectangular domain.

        :param number_of_samples: number of points to draw
        :type number_of_samples: int
        :returns: sampled x and y arrays
        :rtype: list[np.ndarray]
        """
        return [np.random.uniform(self.left, self.right, number_of_samples), np.random.uniform(self.bottom, self.up, number_of_samples)]

class Boltzmann:
    """
    Boltzmann distribution for sampling next measurement points

    The class builds a target distribution from the spread of bootstrapped model
    densities, using the inverse temperature beta to control how sharply the
    density concentrates around the most likely regions.
    """
    
    def __init__(self, bootstrappers, xy_mesh, dxy, beta = 1/0.005): 
        """
        Initialize the Boltzmann target distribution.

        :param bootstrappers: bootstrapped model instances used to estimate the ensemble variance
        :type bootstrappers: list
        :param xy_mesh: tuple ``(X_mesh, Y_mesh)`` containing the evaluation grid
        :type xy_mesh: tuple
        :param dxy: area element for the mesh spacing used in the normalization and entropy calculations
        :type dxy: float
        :param beta: inverse temperature of the Boltzmann distribution
        :type beta: float
        """
        self.bootstrappers = bootstrappers
        self.beta = beta
        self.X_mesh, self.Y_mesh = xy_mesh
        self.dxy = dxy
        self.models_std = self.get_std(self.X_mesh.ravel(), self.Y_mesh.ravel())
        self.update_norm_and_entropy()

    def update_norm_and_entropy(self, beta = None):
        if beta:
            self.beta = beta
        self.lognorm = logsumexp(self.models_std*self.beta) + np.log(self.dxy)# + np.log(self.dy)
        self.mesh = np.exp(self.models_std*self.beta - self.lognorm)
        self.entropy = self.get_entropy()
        self.max = np.max(self.mesh)
        self.min = np.min(self.mesh)

    def get_std(self, x, y):
        """
        Calculate the ensemble standard deviation across bootstrapped models.

        :param x: x coordinates in phase space
        :type x: array-like
        :param y: y coordinates in phase space
        :type y: array-like
        :returns: standard deviation across the bootstrapped model densities at each point
        :rtype: np.ndarray
        """
        density = [b.get_density(x, y) for b in self.bootstrappers]
        return np.std(density, axis=0)

    def get_entropy(self):
        """
        Calculate the entropy of the distribution

        :returns: distribution entropy
        :rtype: float
        """
        ans = - np.sum((self.models_std*self.beta - self.lognorm) @ self.mesh)*self.dxy#*self.dy
        return ans

    def __call__(self, x, y):
        '''
        :param x: coordinate in phase space along Re[beta] axis
        :param y: coordinate in phase space along Im[beta] axis
        :returns: the Boltzmann distribution value at given phase space coordinates
        '''
        #return np.exp(self.get_std(x, y)*self.beta - self.lognorm)

        #coords = np.stack([x.ravel(), y.ravel()], axis=1)
        #corr_coords = (coords + self.mu) @ R(self.theta) 
        #x, y = corr_coords[:, 0].reshape(x.shape), corr_coords[:, 1].reshape(y.shape)
        return np.exp(self.get_std(x, y)*self.beta - self.lognorm)
