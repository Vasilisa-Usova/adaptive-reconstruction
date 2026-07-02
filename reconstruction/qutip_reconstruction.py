""" 
Author: 
    Vasilisa Usova

"""

import numpy as np
import qutip as qt
from time import time
from reconstruction.base_reconstruction import BaseReconstructor

class QuTipReconstructor(BaseReconstructor):
    """
    Reconstructor class for the data simulated with QuTip

    """
    
    def __init__(self, qutip_dm, sampler, **kwargs):
        """
        :param qutip_dm: density matrix of the quantum state
        :type qutip_dm: qutip.Qobj
        :param sampler: sampling strategy for the reconstruction algorithm
        :type sampler: Bootstrapping instance
        
        """
        super().__init__(sampler, **kwargs)
        self.qutip_dm = qutip_dm
        self.meas_time = None

    def measure_points(self, reconstruction_index, x, y, kwargs):
        """ 
        Saves Wigner function values (at coordinates x + 1j*y) in I quadrature.
        Assumes that there is no data in Q quadrature (default for experiments)

        """
        t1 = time()
        bosonic_dim = self.qutip_dm.shape[0] // 2
        measure_operator = qt.tensor(qt.qeye(bosonic_dim), qt.Qobj([[1, 0], [0, -1]]))
        wigner_map = qt.wigner(qt.ptrace(self.qutip_dm*measure_operator, 0), x, y, g = 2)
        self.current_I_measurement = np.diag(wigner_map) + np.random.normal(0, 0.05, x.shape)
        self.current_Q_measurement = np.zeros(x.shape)
        self.meas_time = time() - t1