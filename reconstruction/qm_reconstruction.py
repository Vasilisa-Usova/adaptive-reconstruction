from qm_measurements.SimplifiedComplexSequences import Wigner
from reconstruction.base_reconstruction import BaseReconstructor
import numpy as np
from time import time, sleep
from qm.logger import logger
logger.setLevel('WARNING')

class Reconstructor(BaseReconstructor):
    """
    Reconstructor class for the data measured with QM OPX
    
    """
    
    def __init__(self, QM_instance, reconstructor, sequence_operations, parametrised_wigner_fiunction, scaling, z_scaling, mode = 'separate', **kwargs):
        """
        :param QM_instance: qmManager
        :param sampler: 
        :param sequence_operations: sequence operations for the cat state generation, remains unchanged during the reconstruction
        :param parametrised_wigner_fiunction: function that generates the sequence of Wigner function operations for the given batch of displacements
        :param scaling: scaling factor between the QM pulse amplitudes and desired displacements
        :param z_scaling: scaling factor between the theoretical Wigner function values and measured voltages
        """
        super().__init__(reconstructor, **kwargs)
        self.wigner_operations = parametrised_wigner_fiunction
        self.sequence_operations = sequence_operations
        self.scaling = scaling
        self.z_scaling = z_scaling
        self.qm_instance = QM_instance
        self.mode = mode
        self.new_meas = None

    def check_displacement_range(self, x_batch, y_batch):
        """
        Check that the displacements are within the range that QM can generate
        """
        displ_limit = 5
        x_batch_corr, y_batch_corr = [], []
        for x, y in zip(x_batch, y_batch):
            if (x < displ_limit) and (y < displ_limit) and (x > -displ_limit) and (y > -displ_limit):
                x_batch_corr.append(x)
                y_batch_corr.append(y)
        if not x_batch_corr:
            x_batch_corr, y_batch_corr = [0], [0]
        return x_batch_corr, y_batch_corr

    def send_measurement_to_qm(self, reconstruction_index, x_batch, y_batch, **kwargs):
        """
        Create a sequence in qm-qua and send it to QM
        :param reconstruction_index: iteration number of the reconstruction algorithm
        :param x_batch: batch of coordinates in phase space along Re[beta] axis
        :param y_batch: batch of coordinates in phase space along Im[beta] axis
        """
        if not self.new_meas:
            self.new_meas =  Wigner('QM', self.sequence_operations, self.wigner_operations(x_batch, y_batch, self.scaling), **self.metadata)
            self.new_meas.get_bonded_parameters()
            if self.mode == 'separate':
                self.new_meas.sequence_measurement_size()
            else:
                for parameter in self.new_meas.get_bonded_parameters():
                    parameter({'QM': self.qm_instance})
                self.new_meas.fix_shape_swept_parameters(self.qm_instance)
        else:
            self.new_meas.update_measurement_operations(self.sequence_operations, self.wigner_operations(x_batch, y_batch, self.scaling), self.metadata['metadata'])
        if reconstruction_index == 0:
            self.job = None
            return
        if self.mode == 'separate':
            self.job  = self.qm_instance.qm1.execute(self.new_meas.get_program(**kwargs))
        else:
            self.job = self.qm_instance.qm1.execute(self.new_meas.get_program(**self.qm_instance.get_current_parameters()))

    def get_measurement_from_qm(self):
        """
        Recieves the measured data from QM and reshapes it to the right dimensions
        """
        if not self.job:
            I_measured = np.zeros(self.new_meas.shape_swept_parameter)
            Q_measured = np.zeros(self.new_meas.shape_swept_parameter)
        else:
            while True:
                if not self.job.result_handles.is_processing():
                    Ires = self.job.result_handles.get('I').fetch_all()
                    Qres = self.job.result_handles.get('Q').fetch_all()
                    I_measured = Ires.reshape(self.new_meas.shape_swept_parameter)
                    Q_measured = Qres.reshape(self.new_meas.shape_swept_parameter)
                    break
                else:
                    sleep(0.5e-3)
        current_I_measurement = (I_measured[:,  0] - I_measured[:, 1])*self.z_scaling
        current_Q_measurement = (Q_measured[:,  0] - Q_measured[:, 1])*self.z_scaling
        return current_I_measurement, current_Q_measurement
    
    def measure_points(self, reconstruction_index, x_batch, y_batch, kwargs):
        """
        Measure the last batch of sampled points saved in Queue
        :param reconstruction_index: iteration number of the reconstruction algorithm
        :param x_batch: batch of coordinates in phase space along Re[beta] axis
        :param y_batch: batch of coordinates in phase space along Im[beta] axis
        """
        t1 = time()
        self.send_measurement_to_qm(reconstruction_index, x_batch, y_batch, **kwargs)
        self.current_I_measurement, self.current_Q_measurement = self.get_measurement_from_qm()
        self.meas_time = time() - t1

            