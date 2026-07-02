# -*- coding: utf-8 -*-
"""
Original implementation: 
    Romain Albert
Refactoring, feature additions, and open-source adaptation: 
    Vasilisa Usova

Sequence experiment control and data acquisition orchestration.

This module coordinates the execution of quantum experiments with parameters swept both
by the Quantum Machines hardware and by Python control. It handles HDF5 file creation,
parameter initialisation, and iterative measurement loops with progress tracking.

This module provides lightweight sequence experiment class for quantum machine experiments,
avoiding the need to import the larger measurement framework from the original gitlab repository.

Classes:
    SequenceExperiment: Main orchestrator for multi-sweep experiments.
"""

from qm_measurements.simplified_data_handling import DataSet
from qm_measurements.SimplifiedComplexSequences import SimplifiedComplexSequence
import time, os, itertools
import numpy as np
from tqdm.auto import tqdm
from qm_measurements.hdf5 import HDF5Saver
from qm_measurements.simplified_data_handling import Parameter

class SequenceExperiment:
    """
    Orchestrates quantum machine experiments with mixed parameter sweeping.
    
    This class manages complete measurement workflows where some parameters are swept
    by the QUA program (hardware control) and others are swept by Python (external control).
    It automates parameter initialisation, HDF5 file creation, and data collection with
    progress tracking.
    
    Attributes:
        parameters (dict): Dictionary of all parameters {name: Parameter object}.
        measurements (dict): Dictionary of measurements {name: Measurement object}.
        storage_folder (str): Base folder path for HDF5 file storage.
    """

    def __init__(self, storage_folder = ''):
        """
        :param storage_folder: base folder path for HDF5 file storage. Subdirectories will be created as needed.
        :type storage_folder: str

        """
        self.parameters = {}
        self.measurements = {}
        self.storage_folder = storage_folder

    def add_parameter(self, parameter):
        """
        Add a parameter to the experiment.
        
        :param parameter: Parameter object. Can be ExternalParameter, QMParameter, or QMParameterSweptByProgram.

        """
        self.parameters[parameter.name] = parameter

    def add_measurement(self, measurement):
        """
        Add a measurement to the experiment.
        
        :param measurement: Measurement object Should be a QMMeasurement subclass instance.

        """
        self.measurements[measurement.name] = measurement

    def initialise_fixed_qm_parameters(self):
        """
        Identify and initialise fixed QM parameters.
        
        Fixed parameters are those swept by QM with only a single data point.
        Creates a DataSet containing these fixed parameterse.
        
        :returns: (list of fixed parameter names, DataSet containing fixed parameters)
        :rtype: tuple

        """
        fixed_parameters = [parameter for parameter in self.parameters.keys() if len(self.parameters[parameter].data) == 1 \
                            and self.parameters[parameter].swept_by_instrument]
        string_fixed_parameters = 'Fixed parameters: \n'
        for parameter in fixed_parameters:
            string_fixed_parameters += '\t '+str(self.parameters[parameter])+'\n'                            
        print(string_fixed_parameters)
        dataset = DataSet({parameter :  Parameter(parameter,
                                                  np.array(self.parameters[parameter].data),
                                                  self.parameters[parameter].unit,
                                                  self.parameters[parameter].metadata) \
                                        for parameter in fixed_parameters})
        return [self.parameters[parameter].name for parameter in fixed_parameters], dataset
    
    def intialise_parameter_swept_by_qm(self):
        """
        Identify parameters swept by the QUA program.
        
        Swept QM parameters are those with multiple data points that are swept
        inside the QUA program via QUA loops.
        
        :returns: names of QM-swept parameters
        :rtype: list
        
        """
        swept_by_qm_parameters = [parameter for parameter in self.parameters.keys() if len(self.parameters[parameter].data) > 1 and \
                                          self.parameters[parameter].swept_by_instrument]
        string_swept_by_qm_parameters = 'Parameters swept by QM program: \n'
        for parameter in swept_by_qm_parameters:
            string_swept_by_qm_parameters += '\t '+str(self.parameters[parameter])+'\n'
        print(string_swept_by_qm_parameters)
        return [self.parameters[parameter].name for parameter in swept_by_qm_parameters]
    
    def intialise_parameters_swept_by_python(self):
        """
        Identify parameters swept by Python external control.
        
        Python-swept parameters are those with multiple data points that are varied
        through Python callbacks in the outer loop.
        
        :returns: names of Python-swept parameters
        :rtype: list

        """
        swept_by_python_parameters = [parameter for parameter in self.parameters.keys() if len(self.parameters[parameter].data) > 1 and \
                                      not self.parameters[parameter].swept_by_instrument]
        string_swept_by_python_parameters = 'Parameters swept by Python: \n'
        for parameter in swept_by_python_parameters:
            string_swept_by_python_parameters += '\t '+str(self.parameters[parameter])+'\n'
        print(string_swept_by_python_parameters)
        return [self.parameters[parameter].name for parameter in swept_by_python_parameters]
        
    
    def measure(self, folder = ''):
        """
        Execute the measurement sequence.
        
        Orchestrates the full measurement workflow:
        1. Validates the measurement setup (must have exactly one SimplifiedComplexSequence)
        2. Initialises parameters (fixed, QM-swept, Python-swept)
        3. Creates HDF5 file with appropriate structure
        4. Iterates through Python-swept parameter space, calling measurements at each point
        5. Saves all results to HDF5 with progress tracking
        
        :param folder: Subfolder (relative to storage_folder) for data files. Will be created if it doesn't exist.
        :ptype folder: str
                         
        :returns: dataset with all measurements and parameters
        :rtype: DataSet
    
        """
        # check that there is only one sequence in the measurements
        sequence_meas = None
        for meas in self.measurements.values():
            if isinstance(meas, SimplifiedComplexSequence):
                if not sequence_meas:
                    sequence_meas = meas
                else:
                    raise Exception('This class supports only one sequence')
        if sequence_meas is None:
            raise Exception('No SimplifiedComplexSequence found in measurements.')

        # Estimate time and generate SweptByProgram parameters
        self.estimate_time(sequence_meas)
        list_of_meas = self.measurements.keys()

        # Initialise parameters
        qm_fixed_parameters, dataset = self.initialise_fixed_qm_parameters()  
        qm_sweep_parameters = self.intialise_parameter_swept_by_qm()
        python_sweep_parameters = self.intialise_parameters_swept_by_python()
        all_sweep_parameters = python_sweep_parameters + qm_sweep_parameters

        # Calculate the measurement size and pass corresponding axis labels into measurement datasets
        sequence_meas.sequence_measurement_size()
        all_sweep_parameters_dict = {self.parameters[parameter].name: self.parameters[parameter] for parameter in all_sweep_parameters}       
        for measurement in list_of_meas:
            dataset_measurements = self.measurements[measurement].construct_dataset_before_measurements(all_sweep_parameters_dict)
            #for meas in dataset_measurements.measurements.values():
            #meas.axis_label = python_sweep_parameters + qm_sweep_parameters 
            dataset.fuse_another_dataset(dataset_measurements)
        
        # Create the HDF5 file 
        fname = time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime())
        for par in all_sweep_parameters:
            fname += '_'+par
        fname += '.hdf5'
        try:
            os.makedirs(self.storage_folder+folder)
        except FileExistsError:
            pass
        saver = HDF5Saver(self.storage_folder+folder+fname, dataset)

        # Calculate iteration indices only for Python-swept parameters; QM sweep is handled inside the sequence measurement
        indices = itertools.product(*(np.arange(len(self.parameters[p].data)) for p in python_sweep_parameters))
        total_size = np.prod([len(self.parameters[p].data) for p in python_sweep_parameters]) if python_sweep_parameters else 1
    
        # Iterate over parameters and measurements, save the data into the HDF5 file
        try:
            with tqdm(indices, total = total_size, desc='Measurement progress') as pbar:
                for idx in pbar:
                    for i, parameter in enumerate(python_sweep_parameters):
                        self.parameters[parameter](idx[i])
                    for measurement in list_of_meas:
                        current_dict_of_param_values = {self.parameters[p].name: self.parameters[p].data[0] for p in qm_fixed_parameters}
                        print('current_dict_of_param_values \n', current_dict_of_param_values)
                        print('IDX: ', idx)
                        dataset_measurements = self.measurements[measurement](current_dict_of_param_values)
                        saver(idx, dataset_measurements)
        except KeyboardInterrupt:
            print("Measurement terminated. You may need to terminate connection to QM.")
            

    def estimate_time(self, sequence_meas):
        """
        Estimate total experiment execution time.
        Can be called outside of measure function to estimate the 
        measurement time before the QUA program execution.
        
        Calculates expected runtime based on parameter space, averages, and wait times.
        Prints formatted time estimate to console.
        
        :param sequence_meas: SimplifiedComplexSequence instance to get parameters
        """
        if sequence_meas.swept_parameters == []:
            for p in sequence_meas.get_parameters():
                self.add_parameter(p)
        exper_time = self.parameters['wait_time'].data[0]*self.parameters['averages'].data[0]
        for parameter in set(self.parameters.keys()) - set(['averages', 'wait_time', 'readout_pulse']):
            try:
                exper_time *= len(self.parameters[parameter].data)
            except:
                raise Exception('Only averages and wait_time QMParameters are allowed to be single-valued')
        print('Estimated time: ', time.strftime('%H:%M:%S', time.gmtime(exper_time)))
