""" 
Author: 
    Vasilisa Usova

"""

import numpy as np
import random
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
        self.single_shot = False
        self.number_of_shots = 100
        self.g = 2 # quadrature convention

    def measure_points(self, reconstruction_index, x, y, kwargs):
        """ 
        Saves Wigner function values (at coordinates x + 1j*y) in I quadrature.
        Assumes that there is no data in Q quadrature (default for experiments)

        """
        t1 = time()
        bosonic_dim = np.max(self.qutip_dm.dims[0])
        if len(self.qutip_dm.dims[0]) > 1: # cavity + qubit
            measure_operator = qt.tensor(qt.qeye(bosonic_dim), qt.Qobj([[1, 0], [0, -1]]))
            wigner_map = qt.wigner(qt.ptrace(self.qutip_dm*measure_operator, 0), x, y, g = self.g)
        else: # cavity only
            wigner_map = qt.wigner(self.qutip_dm, x, y, g = self.g)
        if self.single_shot:
            probs = 0.5*(1 + np.pi/2*np.diag(wigner_map)) # for positive mapping
            parities = np.zeros(probs.shape)
            for i in range(len(probs)):
                parities[i] = np.mean(np.array([random.choices([1, -1], weights=[probs[i], 1 - probs[i]]) for j in range(self.number_of_shots)]))
            self.current_I_measurement = parities*2/np.pi
        else:
            self.current_I_measurement = np.diag(wigner_map) + np.random.normal(0, 0.05, x.shape)
        self.current_Q_measurement = np.zeros(x.shape)
        self.meas_time = time() - t1