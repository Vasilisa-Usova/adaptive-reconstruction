# -*- coding: utf-8 -*-
"""
Original implementation: 
    Romain Albert
Refactoring and open-source adaptation: 
    Vasilisa Usova

Light version of QM.py - simplified Quantum Machines driver without config generation.
Configuration is expected to be loaded from a file.

"""

from qm import QuantumMachinesManager
import qm.qua as qua
from qm.octave.octave_manager import ClockMode
from qm.octave import QmOctaveConfig
import time
import json
import os
import numpy as np
from qualang_tools.loops import from_array



class QMDriver:
    """
    Lightweight Quantum Machines manager for executing QUA programs.
    Configuration is expected to be loaded from a JSON file.
    
    Parameters
    -----------
    id_string: str
        IP::port of the quantum machine (e.g., "192.168.0.1::9090")
    config_path: str
        Path to JSON file containing QM configuration dictionary
    octave_id: str, optional
        IP::port of the Octave device, if present
    set_octave_clock: bool
        Whether to set Octave clock to external 10MHz
    """
    
    def __init__(self,
                 id_string,
                 config_path,
                 octave_id=None,
                 mapping='default',
                 set_octave_clock=False):
        """
        Initialise light QM driver and load configuration.

        :param id_string: IP::port of the quantum machine
        :type id_string: str
        :param config_path: path to JSON file containing QM configuration dictionary
        :type config_path: str
        :param octave_id: IP::port of the Octave, if present
        :type octave_if: str
        :param set_octave_clock: if True, set Octave clock to external 10MHz
        ptype set_octave_clock: bool
        
        """
        
        # Init variables
        self.qm1 = None
        self.id = id_string
        self.config = None
        self.devtype = "QM"
        self.set_octave_clock = set_octave_clock
        
        # Parse IP and port
        self.ip, self.opx_port = id_string.split('::')
        
        # Load configuration from file
        self.load_config_from_file(config_path)
        
        # Octave setup
        if octave_id:
            self.octave = True
            self.octave_id = octave_id
            self.mapping = mapping
            
            self.octave_ip, self.octave_port = self.octave_id.split('::')
            self.octave_port = int(self.octave_port)
            
            self.octave_config = QmOctaveConfig()
            self.octave_config.add_device_info(self.octave_id, self.octave_ip, self.octave_port)
            self.octave_config.set_calibration_db('')
            
            if self.mapping == 'default':
                self.octave_config.set_opx_octave_mapping([("con1", self.octave_id)])
            else:
                self.octave_config.add_opx_octave_port_mapping(self.mapping)
        else:
            self.octave = False
        
        # Create QM manager
        if self.octave:
            self.qmManager = QuantumMachinesManager(self.ip, self.opx_port, octave=self.octave_config)
        else:
            self.qmManager = QuantumMachinesManager(self.ip, self.opx_port)
        
        # Tracking variables
        self.last_program = None
        self.last_compile_program = None
        self.initialized = False
        self.counter_job = 0
    
    def load_config_from_file(self, config_path):
        """
        Load QM configuration from a JSON file.
        
        :param config_path: path to JSON configuration file
        :ptype config_path: str
        
        """
        expanded_path = os.path.expanduser(config_path)
        try:
            with open(expanded_path, 'r') as f:
                self.config = json.load(f)
            print(f"Configuration loaded from {expanded_path}")
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found: {expanded_path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in configuration file: {e}")
    
    def init(self):
        """
        Initialise QM connection and apply configuration.
        
        Opens connection to the Quantum Machines hardware, loads the configuration,
        and optionally configures Octave clock. Resets job counter and program cache.
        Must be called before execute_program().

        """
        if not self.config:
            raise RuntimeError("No configuration loaded. Call load_config_from_file() first.")
        
        self.set_config()
        
        if self.octave and self.set_octave_clock:
            try:
                self.qm1.octave.set_clock(self.octave_id, clock_mode=ClockMode.External_10MHz)
            except Exception as e:
                print(f"Warning: Could not set octave clock: {e}")
        
        self.last_program = None
        self.last_compile_program = None
        self.initialized = True
        self.counter_job = 0
        
        print('Init time: ' + time.strftime("%d %b %H:%M:%S", time.localtime()))
        print('QM version: ' + str(self.qmManager.version()))
        print('QM id: ' + str(self.id))
    
    def set_config(self):
        """
        Send configuration to the Quantum Machines manager.
   
        """
        self.qm1 = self.qmManager.open_qm(self.config, close_other_machines=False)
    
    def close(self, close_others=False):
        """
        Close connection to the Quantum Machines hardware.
        
        :param close_others: If True, close all QM instances. If False, close only this instance.
        :ptype close_others: bool
        """
        if not close_others:
            if self.initialized:
                self.qm1.close()
        else:
            self.qmManager.close_all_quantum_machines()
        
        self.initialized = False
    
    def __del__(self):
        """Destructor to close connection when deleted."""
        try:
            self.close()
        except Exception:
            pass
    
    def execute_program(self, program):
        """
        Execute a QUA program and return the job result.
        Implements job queue reuse and automatic QM restart on job limit.

        """
        MAX_JOBS = 5000
        
        if (self.counter_job is None) or (self.counter_job > MAX_JOBS):
            print('Reached max number of jobs, restarting QM.')
            self.init()
        
        # Recompile only if program changed
        if self.last_program != program:
            self.last_program = program
            self.last_compile_program = self.qm1.compile(program)
        
        self.counter_job += 1
        
        # Execute with retry
        number_retry = 2
        for i in range(number_retry):
            try:
                pending_job = self.qm1.queue.add_compiled(self.last_compile_program)
                return pending_job.wait_for_execution()
            except Exception as e:
                if i == number_retry - 1:
                    raise
                print(f"Job execution failed (attempt {i+1}), retrying: {e}")
        
        raise RuntimeError('Maximum retries for QM job execution reached.')

    def get_IF_frequencies(self, elemnt, freq):
        raise NotImplementedError('Not implemented in this version of the driver. Define it to make it compatible with the rest of your code')

def create_loop(qua_variable, array):
    """
    Create QUA loop structure for parameter sweeping.
    
    Automatically selects the optimal loop type based on the array properties:
    - Single value: for_each_ with one element
    - Linear spacing: for_ with start, stop, step for efficiency
    - Non-linear spacing: for_each_ to handle arbitrary point arrays
    
    :param qua_variable: QUA variable to use as loop iterator.
    :param array (array-like): Array of values to sweep over.
        
    :returns: QUA loop structure (for_ or for_each_).
    """
    # We check if the sweep is linear, in that case we use a simple for_, otherwise, we use a
    #  for_each_

    if len(array) == 1:
        return qua.for_each_(qua_variable, array)
    elif np.isclose(np.std(np.diff(array)), 0):
        # linear sweep
        return qua.for_(*from_array(qua_variable, array))
    else:
        return qua.for_each_(qua_variable, array)