"""
Original implementation: 
    Vasilisa Usova 
Code review and feedback: 
    Ian Yang

Pulse sequence handling for Quantum Machines experiments.

This module provides sequence and pulse management for QM experiments.
It automatically detects whether it is IQ or single shot measurement and creates
corresponding streams and buffers. For each operation in the pulse sequence, it
creates correct QUA variables and loops. It can be used stand-alone (as long as
you provide readout pulse, waiting time between experiments, and number of 
averages), or in a SequenceExperiment, which will handle saving the data in the 
correct fromat in hfd5 file and external Python loops.

QM should be initialised beforehand.

Key classes:
    RecursivePulseManager: Recursive construction of QUA loops and operations.
    SimplifiedComplexSequence: Sequence definition wrapper for QMMeasurement execution.
    Wigner: Specialized sequence subclass for Wigner tomography.
"""

import qm.qua as qua
from queue import Queue
import numpy as np
import functools
from copy import deepcopy
import re
import json

from qm_measurements.simplified_measurement_base import QMMeasurement, QMParameterSweptByProgram
from qm_measurements.qm_driver import create_loop


class IQStreamsBuffer:
    """
    Buffer container for IQ readout streams in QUA programs.
    Stores declared QUA streams and fixed variables for in-phase (I) and quadrature (Q)
    outputs for each readout channel.

    """

    def __init__(self, readouts):
        """
        :param readouts (iterable): names of readout channels.

        """
        self.Q_stream = {}
        self.I_stream = {}
        self.I = {}
        self.Q = {}
        for ro_name in readouts:
            self.Q_stream.update({ro_name: qua.declare_stream()})
            self.I_stream.update({ro_name: qua.declare_stream()})
            self.Q.update({ro_name: qua.declare(qua.fixed)})
            self.I.update({ro_name: qua.declare(qua.fixed)})

class SingleShotBuffer:
    """
    Buffer container for single-shot measurement readouts.
    Stores declared QUA streams and state variables for each readout channel.

    """

    def __init__(self, readouts):
        """
        :param readouts: names of readout channels
        :type readouts: list

        """
        self.state_stream = {}
        self.state = {}
        for ro_name in readouts:
            self.state_stream.update({ro_name: qua.declare_stream()})
            self.state.update({ro_name: qua.declare(bool)})

def check_json_compatibility(sequence):
    """
    Ensure a sequence can be encoded as JSON-compatible objects.

    Converts iterable values to lists and serialises unsupported objects as strings.
    This is used to prepare sequence metadata for storage and compatibility checks.

    :param sequence: sequence definition list of (operation, values, element, metadata) tuples
    :type: list of tuple

    :returns: cleaned sequence with JSON-serialisable values and metadata.
    :rtype: list of tuple

    """
    modified_sequence = []
    for operation, values, element, metadata in sequence:
        #print('In check', operation, values, element, metadata)
        #name = metadata['name'] if 'name' in metadata.keys() else ''
        if 'I_cond_value' in metadata.keys():
            metadata.pop('I_cond_value')
            metadata.pop('Q_cond_value')
        if hasattr(values, '__len__') and not isinstance(values, list):
            values = values.tolist()
        try:
            json.dumps(tuple([operation, values, element, metadata]))
            modified_sequence.append(tuple([operation, values, element, metadata]))
        except TypeError:
            modified_sequence.append(tuple([operation, str(values), element, metadata]))
    return modified_sequence

class RecursivePulseManager(object):
    """
    Recursively builds and executes QUA loops for pulse sequence operations.

    Handles nested parameter sweeps, shared and coupled operations, and integrates
    IQ/single-shot readout handling into a QUA program structure.

    """

    def __init__(self, operations, qm_instance, IQ_instance, SH_instance, readouts, **kwargs):
        """
        Initialise the recursive pulse manager.

        :param operations: sequence operations as (operation, values, element, metadata)
        :type operations: list of tuple
        :param qm_instance: QM driver instance with helper methods
        :type qm_instance: QMDriver 
        :param IQ_instance: IQ stream buffer container
        :type IQ_instance: IQStreamsBuffer 
        :param SH_instance: Single-shot state buffer container
        :type SH_instance: SingleShotBuffer 
        :param readouts: readout channel names
        :type readouts: list
        :param kwargs: Required keyword arguments:
            * ``wait_time``
            * ``averages``
            * ``readout_pulse_<name>`` for each readout channel
        :type kwargs: dict

        """
        self.qm_instance = qm_instance
        self.IQ = IQ_instance
        self.SH = SH_instance
        self.readout_pulses = {}
        try:
            for ro_name in readouts:
                self.readout_pulses.update({ro_name: kwargs['readout_pulse{}'.format(ro_name)]})
            self.wait_time = kwargs['wait_time']
        except:
            raise Exception('Please define readout_pulse, wait_time for QM')

    def get_qua_variable(self, operation, value, element):
        """
        Create QUA loop variables for a single operation.

        Converts operation values into QUA-declared variables and corresponding sweep lists.
        Handles wait, frequency, frame rotation, complex and real pulse amplitude sweeps.

        :param operation: operation name (e.g., 'wait', 'frequency', pulse name)
        :type operation: str
        :param value: value or array of values to sweep
        :param element: element for the operation
        :type element: str

        :returns: tuple (parameter_to_change, list_of_parameter_values) for the QUA loop

        """
        if hasattr(value, '__len__'): # if the operation parameter is varied (has a list of values)
            if operation == 'wait':
                parameter_to_change = qua.declare(int)
                list_of_parameter_values = np.rint(np.array(value)*1e9/4).astype(np.int32).tolist()
                if np.min(list_of_parameter_values) == 0 or np.max(list_of_parameter_values) > np.power(2, 31) - 1:
                    raise Exception('Wait is outside of the parameter range. Unexpected results may occur')
            elif operation == 'frequency':
                parameter_to_change = qua.declare(int)
                list_of_parameter_values = np.rint(self.qm_instance.get_IF_frequencies(element, value)).astype(np.int64).tolist()
            elif operation == 'frame_rotation':
                parameter_to_change = qua.declare(qua.fixed)
                list_of_parameter_values = [float(v) for v in list(value)]#value.tolist() if type(value) is not list else value
            # otherwise we deal with the pulse; it can have complex and real amplitude
            # we consider cases separately to reduce the amount of for_each_ loops in qua program (QM recommendeds to use not too many for_each_ loops)
            else:
                # type of the pulse could be efficiently stored in the metadata, not like now!
                if len(np.shape(value)) == 1:
                    if np.iscomplexobj(value): # amp is complex and has a list of values
                        parameter_to_change = [qua.declare(qua.fixed), qua.declare(qua.fixed)]
                        list_of_parameter_values = [[float(np.real(v)) for v in list(value)], [float(np.imag(v)) for v in list(value)]]#value.tolist() if type(value) is not list else value
                    else: # amp is real and has a list of values
                        parameter_to_change = qua.declare(qua.fixed)
                        list_of_parameter_values = [float(v) for v in list(value)]
                elif len(np.shape(value)) == 2: # amp  and time of the pulse are coupled
                    if np.iscomplexobj(value):
                        raise Exception('Please use frame rotation if you can. Only real amp is supported :(')
                    parameter_to_change = [qua.declare(qua.fixed), qua.declare(int)]
                    list_of_parameter_values = [[float(v) for v in list(value[0])], np.rint(np.array(value[1])*1e9/4).astype(np.int32).tolist()]
                else:
                    raise Exception('You can only define pulses with specific duration for specific amplitude. So, your array should look like [[amp_list], [duration_list]]')
        else: 
            list_of_parameter_values = None
            if operation == 'condition':
                parameter_to_change = float(value)
            elif operation == 'frequency':
                parameter_to_change = self.qm_instance.get_IF_frequencies(element, [value])[0]        
            elif operation == 'wait':
                parameter_to_change = int(value*1e9/4)
            else: #amp is complex or real, but has a single value or single value frame rotation    
                parameter_to_change = value
        
        return parameter_to_change, list_of_parameter_values

    def define_qua_metadata(self, metadata, condition):
        """
        Defines metadata for a pulse operation.

        Adds default alignment for each operation (if not stated otherwise with {'align': False})
        and declares conditional readout variables when a conditional operation is present.

        :param metadata: metadata for the current operation.
        :type metadata: dict
        :param condition: whether this operation is conditional
        :param condition: bool

        :returns: updated metadata dictionary
        :rtype: dict
        """
        constructed_metadata = metadata
        constructed_metadata['align'] = metadata['align'] if 'align' in metadata.keys() else True
        if condition:
            constructed_metadata['I_cond_value'] = qua.declare(qua.fixed)
            constructed_metadata['Q_cond_value'] = qua.declare(qua.fixed)
            #constructed_metadata['wait'] = metadata['wait'] 
        #if 'condition_pulse' in metadata.items():
        #    constructed_metadata['condition_pulse'] = metadata['condition_pulse']
        return constructed_metadata

    def check_operation_is_shared(self, operation_idx):
        first_idx_shared, group_idx_shared = -1, -1
        for group_idx in self.shared_operations_dict.keys():
            if operation_idx in self.shared_operations_dict[group_idx]['indices']:
                first_idx_shared = self.shared_operations_dict[group_idx]['indices'][0]
                group_idx_shared = group_idx
                break
        return first_idx_shared, group_idx_shared

    def remove_shared_variables(self, set_of_indices):
        #print('Shared')
        for shared_group_id in self.shared_operations_dict.keys():
            shared_group = self.shared_operations_dict[shared_group_id]['indices']
            set_of_indices -= set(shared_group[1:])
            '''
            for i in range(1, len(shared_group)):
                idx = shared_group[i]
                #print(idx, shared_group)
                for j, coupled_group in enumerate(self.coupled_operations_list):
                    if idx in coupled_group:
                        #print('Removing')
                        self.coupled_operations_list[j].remove(idx)
                        set_of_indices.remove(idx)
                '''
        return set_of_indices

    def define_qua_variables(self, operations):
        """
        Construct the list of QUA operations to execute.

        Converts each provided operation into a dictionary containing the operation 
        name, QUA variable, its sweep list, element, and metadata. Handles shared 
        variables by reusing  previously declared QUA variables when necessary.

        :param operations: sequence of operations to translate from user-friendly 
        representation to QUA
        :type operations: list of tuple

        """
        self.qua_operations = []
        for idx, (operation, value, element, metadata) in enumerate(operations):
            first_operation_idx_shared, group_idx_shared = self.check_operation_is_shared(idx)
            shared_mode = True
            if (first_operation_idx_shared >= 0) and self.shared_operations_dict[group_idx_shared]['tracked']: # shared variable is already created
                var, var_list = self.qua_operations[first_operation_idx_shared]['var'], self.qua_operations[first_operation_idx_shared]['var_list']
                shared_mode = False if self.shared_operations_dict[group_idx_shared]['mode'] == 'opposite' else True
            elif (first_operation_idx_shared >= 0) and not self.shared_operations_dict[group_idx_shared]['tracked']: # shared variable is not yet created
                self.shared_operations_dict[group_idx_shared]['tracked'] = True
                var, var_list = self.get_qua_variable(operation, value, element)
            else: # usual variable
                var, var_list = self.get_qua_variable(operation, value, element)
            qua_metadata = self.define_qua_metadata(metadata, condition = eval("operation =='condition'"))
            qua_metadata['shared_mode'] = shared_mode
            self.qua_operations.append(dict([('operation', operation), ('var', var), ('var_list', var_list), ('element', element)], **qua_metadata))

    def define_qua_loops(self):#, coupled_operations_list):
        """
        Define loop structure for QUA parameter sweeps.

        Builds a queue of indices and groups for nested loop execution.
        Shared variables are removed from later loop definitions, and coupled
        operations are grouped together.

        """
        self.queue = Queue()
        set_of_indices = set(np.arange(0, len(self.qua_operations)))
        set_of_indices = self.remove_shared_variables(set_of_indices)
        for idx in range(len(self.qua_operations)):
            try:
                for group in self.coupled_operations_list:
                    if (idx in group) and (idx in set_of_indices):
                        self.queue.put(list(group))
                        #print('Qua Loop puts group', list(group))
                        set_of_indices = set_of_indices.difference(set(group))
            except:
                raise Exception('Coupled parameters list should be a list of lists. Example: [[1, 4], [2, 5]]')
            if idx in set_of_indices:
                #print('Qua Loop puts idx', idx)
                self.queue.put(idx)

    def get_qua_variables_for_loop(self, idx):
        """
        Retrieve QUA variables and value lists for a loop iteration.
        Supports single loop indices, coupled parameter groups, and complex amplitude sweeps.

        :param idx: index or iterable of indices (for couppled parameters) from the loop queue.

        :returns: (tuple(qua variable(s)), tuple(sweep values)).
        """
        if hasattr(idx, '__len__'): # if coupled parameters
            #print('in iterator: ', tuple([str(self.qua_operations[i][1]) for i in idx]), tuple([self.qua_operations[i][2] for i in idx]))
            idx = set(idx)
            if len(idx) == 1: # all the coupled operations are shared
                myidx = idx.pop() # get element from one-element set
                return self.qua_operations[myidx]['var'], self.qua_operations[myidx]['var_list']
            for_each_vars, for_each_lists = [], []
            for i in idx:
                if hasattr(self.qua_operations[i]['var'], '__len__'):
                    for_each_vars += self.qua_operations[i]['var']
                    for_each_lists += self.qua_operations[i]['var_list']
                else:
                    for_each_vars.append(self.qua_operations[i]['var'])
                    for_each_lists.append(self.qua_operations[i]['var_list'])
            return tuple(for_each_vars), \
                   tuple(for_each_lists)
        elif hasattr(self.qua_operations[idx]['var'], '__len__'): # if complex ampl
            #print('in iterator: ', str(self.qua_operations[idx][0]), self.qua_operations[idx][1], self.qua_operations[idx][2])
            return tuple([complex_ampl for complex_ampl in self.qua_operations[idx]['var']]), tuple([complex_ampl_list for complex_ampl_list in self.qua_operations[idx]['var_list']])

        else:
            #print('in iterator: ', str(self.qua_operations[idx][0]), self.qua_operations[idx][1], self.qua_operations[idx][2])
            return self.qua_operations[idx]['var'], self.qua_operations[idx]['var_list']

    def get_play_condition(self, qua_operation):
        """
        Build a QUA condition expression for conditional operations.

        Uses stored conditional pulse variables and the operation metadata to create a
        boolean expression that can be passed to QUA play commands.
        To be improved.

        :param qua_operation: operation dictionary with metadata
        :type qua_operation: dict

        :returns: QUA boolean expression for the condition, or None if not conditional.

        """
        if 'condition_pulse' in qua_operation.keys():
            cond_pulse_number = qua_operation['condition_pulse']
            number_part = re.split('<|>', qua_operation['condition'])[1]
            if 'I' in qua_operation['condition']:
                return self.qua_operations[cond_pulse_number]['I_cond_value'] < float(number_part) if '<' in qua_operation['condition'] else self.qua_operations[cond_pulse_number]['I_cond_value'] > float(number_part)
            else:
                return self.qua_operations[cond_pulse_number]['Q_cond_value'] < float(number_part) if '<' in qua_operation['condition'] else self.qua_operations[cond_pulse_number]['Q_cond_value'] > float(number_part)
        else:
            return None
        
    def apply_operation(self, qua_operation):
        """
        Apply a single QUA operation from the defined operation dictionary.

        Handles wait, frame rotation, reset, frequency updates, readout measurements,
        conditional readouts, and pulse play operations. Automatically aligns after each operation,
        unless specified otherwise.

        :param qua_operation: operation dictionary created in define_qua_variables()
        :type qua_operation: dict
        """
        operation, value, element = qua_operation['operation'], qua_operation['var'], qua_operation['element']
        if operation == 'wait':
            qua.wait(value, element) if element != '' else qua.wait(value)
        elif operation == 'frame_rotation':
            qua.frame_rotation(value, element)
        elif operation == 'reset_frame':
            qua.reset_frame(element)
            #qua.fast_frame_rotation(np.cos(value), np.sin(value), element)
        elif operation == 'frequency':
            qua.update_frequency(element, value, keep_phase = False)
        elif 'readout' in operation:
            ro_name = operation.replace('readout', '')
            if 'condition_pulse' in qua_operation.keys():
                # not compatible with single shot whatever it is
                with qua.if_(self.get_play_condition(qua_operation)):
                    qua.measure(self.readout_pulses[ro_name] * qua.amp(value), element, None,
                                        (self.readout_pulses[ro_name]+"_integW1", "out1", self.IQ.I[ro_name]), 
                                        (self.readout_pulses[ro_name]+"_integW2", "out1", self.IQ.Q[ro_name])) 
                    qua.save(self.IQ.I[ro_name], self.IQ.I_stream[ro_name])
                    qua.save(self.IQ.Q[ro_name], self.IQ.Q_stream[ro_name])
            else:
                qua.measure(str(self.readout_pulses[ro_name]) * qua.amp(value), element, None,
                                        (self.readout_pulses[ro_name]+"_integW1", "out1", self.IQ.I[ro_name]), 
                                        (self.readout_pulses[ro_name]+"_integW2", "out1", self.IQ.Q[ro_name])) 
                qua.save(self.IQ.I[ro_name], self.IQ.I_stream[ro_name])
                qua.save(self.IQ.Q[ro_name], self.IQ.Q_stream[ro_name])
                if ('ro_threshold_I' in qua_operation.keys()) and ('ro_threshold_Q' in qua_operation.keys()):
                    qua.assign(self.SH.state[ro_name], (self.IQ.I[ro_name] < qua_operation['ro_threshold_I']) & (self.IQ.Q[ro_name] < qua_operation['ro_threshold_Q']))  
                    qua.save(self.SH.state[ro_name], self.SH.state_stream[ro_name])
                elif ('ro_threshold_I' in qua_operation.keys()) or ('ro_threshold_Q' in qua_operation.keys()):
                    raise Exception('Please define both thresholds')
            # qua.wait(int(self.wait_time*1e9/4))
        elif operation == 'condition':
            qua.measure(self.readout_pulses[ro_name] * qua.amp(value), element, None,
                                (self.readout_pulses[ro_name]+"_integW1", "out1", qua_operation['I_cond_value']), 
                                (self.readout_pulses[ro_name]+"_integW2", "out1", qua_operation['Q_cond_value']))
            qua.wait(int(qua_operation['wait']*1e9/4)) 
        else:
            if 'delay_by' in qua_operation.keys():
                qua.wait(np.rint(qua_operation['delay_by']*1e9/4).astype(np.int32), element)
            play_condition = self.get_play_condition(qua_operation)
            if hasattr(value, '__len__'): # amp is a complex value from the list of values
                if value[1].is_int():
                    # pulse length sweep - to be improved
                    if not qua_operation['shared_mode']:
                        raise Exception('No sharing in oppposite mode is possible for time sweep')
                    qua.play(operation*qua.amp(value[0]), element, duration = value[1], condition = play_condition)
                else:
                    # pulse amp sweep
                    if qua_operation['shared_mode'] == False: 
                        qua.play(operation*qua.amp(value[0], 0, -value[1], 0), element, condition = play_condition) #was before
                    else:
                        qua.play(operation*qua.amp(value[0], 0, -value[1], 0), element, condition = play_condition) #was before
            elif isinstance(value, (float, complex, int)): # amp has a single value
                if 'IQ' in qua_operation.keys():
                    if qua_operation['IQ']:
                        qua.play(operation*qua.amp(value), element, condition = play_condition) # was before
                else:
                    if isinstance(value, (complex)):
                        qua.play(operation*qua.amp(np.real(value), 0, -np.imag(value), 0), element, condition = play_condition) 
                    else:
                        qua.play(operation*qua.amp(value), element, condition = play_condition) 
            else: # amp is a real value from the list of values
                if qua_operation['shared_mode'] == False: 
                    qua.play(operation*qua.amp(-value), element, condition = play_condition)
                else:
                    qua.play(operation*qua.amp(value), element, condition = play_condition)

        if qua_operation['align']:
            qua.align()

    def iterate_over_operations(self):
        """
        Recursively execute the queued QUA operations.

        Traverses the loop queue and applies operations recursively, using the
        appropriate QUA loop construct for each parameter or parameter group.

        """
        if self.queue.empty():   
            #with qua.strict_timing_():     
            for operation in self.qua_operations:
                self.apply_operation(operation)
            qua.wait(int(self.wait_time*1e9/4))
            return 

        var, var_list = self.get_qua_variables_for_loop(self.queue.get())
        if not hasattr(var_list, '__len__'):
            self.iterate_over_operations()
        elif isinstance(var_list, tuple) and isinstance(var, tuple):
            with qua.for_each_(var, var_list):
                self.iterate_over_operations()
        else:
            with create_loop(var, var_list):
                self.iterate_over_operations()

class SimplifiedComplexSequence(QMMeasurement):
    """
    Pulse sequence wrapper for QM measurements.

    This class defines a pulse sequence in terms as a list of tuples
        (operation, element, vlues, metadata),
    extracts swept parameters, constructs readouts, and generates the QUA program
    for execution using the QMMeasurement interface.

    """

    def __init__(self, qm_instance, operations, name = 'sequence', metadata = {}):
        if metadata == {}:
            metadata = check_json_compatibility(operations)
        super().__init__(name, qm_instance, metadata)
        self.coupled_operations_list = [[]]
        self.shared_operations_dict = {}
        self.operations = operations
        self.define_readouts()
        self.swept_parameters = []

    def get_order_swept_parameters(self, *args, **kwargs):
        """
        Return ordered swept parameter names for this sequence.
        
        :returns: ordered list of names of the parameters swept by QM in sequence
        :rtype: list
        
        """
        return [p.name for p in self.swept_parameters]
    
    def sequence_measurement_size(self):
        """
        Computes the product of swept parameter dimensions and stores the shape
        in self.shape_swept_parameter for result reshaping and calculates the
        total measurement size.

        :returns: total number of measurement points
        :rtype: int
        
        """
        # calculates the measurement size if you use the class outside of Experiment class
        # not for coupled parameters
        self.shape_swept_parameter = [len(par.data) for par in self.swept_parameters]
        self.size_measurement = functools.reduce(lambda number_element, size: number_element*size, 
                                                 self.shape_swept_parameter,
                                                 1)
        return self.size_measurement

    def estimate_time(self, waiting_time):
        """
        Estimate execution time based on sequence parameter sweeps.

        :param waiting_time: waiting time between experiments in seconds
        :type waiting_time: float

        :returns: estimated total measurement time
        :rtype: float 
        """
        time = waiting_time
        coupled_operations_idx = []
        for i, (operation, values, element, name) in enumerate(self.operations):
            if i not in coupled_operations_idx:
                if hasattr(values, '__len__'):
                    time = time*len(values) if len(np.shape(values)) == 1 else time*np.shape(values)[1]
                for group in self.coupled_operations_list:
                    if i in group:
                        coupled_operations_idx += group
        return time


    def get_parameters(self, operations = None):
        """
        Extract swept parameters from the sequence operations.

        Iterates over the sequence definition and converts any list-valued operation
        into QMParameterSweptByProgram objects for later measurement setup.

        :param operations (optional): Sequence operations to inspect.
        If None, uses self.operations.
        :type operations: list of tuple

        :returns: parameters swept in a sequence
        :rtype: list of QMParameterSweptByProgram objects

        """

        if not operations:
            operations = self.operations
        for (operation, value, element, metadata) in operations:
            if operation == 'condition':
                continue
            if hasattr(value, '__len__'):
                name = metadata['name'] 
                if name not in self.get_order_swept_parameters():
                    if len(np.shape(value)) == 1:
                        self.swept_parameters.append(QMParameterSweptByProgram(name, value, ''))
                    elif len(np.shape(value)) == 2:
                        self.swept_parameters.append(QMParameterSweptByProgram(name, np.arange(0, len(value[0])), ''))
        return self.swept_parameters

    def define_readouts(self, operations = None):
        """
        Identify readout channels and single-shot mode from sequence operations.

        Scans the operations for any readout actions and sets the sequence readout
        names and single-shot flag appropriately.

        :param operations (optional): Sequence operations to inspect.
        If None, uses self.operations.
        :type operations: list of tuple
        """
        self.readouts = []
        self.single_shot = False
        if not operations:
            operations = self.operations
        for (operation, value, element, metadata) in operations:
            if 'readout' in operation:
                ro_name = operation.replace('readout', '')
                self.readouts.append(ro_name)
                if ('ro_threshold_I' in metadata.keys()) or ('ro_threshold_Q' in metadata.keys()):
                    self.single_shot = True


    def generate_all_params(self, list_of_params):
        """
        Combines explicitly provided Python parameters with those swept by the QUA sequence.

        :param list_of_params: Parameter names from experiment setup.
        :type list_of_params: list of parameter objects generated outside of QUA sequence

        :returns: all unique parameter names 
        :rtype: list
        """

        self.python_params = list(set(list(list_of_params.keys())) | set([p.name for p in self.swept_parameters]))
        return self.python_params

    def couple_operations(self, coupled_operations_list):
        """
        Couple operations to sweep their parameters synchronously (in parallel).
        
        When operations are coupled, they iterate through their value arrays in lockstep,
        similar to Python's zip(). This creates synchronized nested loops in the QUA program.
        All operations in a coupled group must have the same number of sweep points and
        the same parameter name.
        
        Use coupling when you want to maintain a fixed relationship between parameters
        during sweeps, e.g., sweeping an amplitude and a phase together such that
        they always execute at corresponding indices.
        
        :param coupled_operations_list: Groups of operation indices to couple.
        Each group is a list of indices referring to positions in self.operations. Operations 
        in the same group will iterate synchronously.
        :type coupled_operations_list: list of lists
                
        Example: Couple operations 0,1,5 together and 7,8 together:
                sequence_measurement.couple_operations([[0, 1, 5], [7, 8]])
            
        Note:
            - All operations in a group must have identical parameter names
            - All operations in a group must have the same number of sweep points
            - Invalid structure (e.g., not a list of lists) raises an exception
        """
        self.coupled_operations_list = coupled_operations_list
        if len(np.shape(np.array(self.coupled_operations_list, dtype=object))) != 2:
            try:
                if np.shape(self.coupled_operations_list)[0] > 1: #so coupling different number of parameters works (e.g. [[1,2,3], [4,5]])
                    raise Exception('Coupled parameters list should be a list of lists. Example: [[1, 4], [2, 5]]')
            except ValueError:
                pass                
        for group in self.coupled_operations_list:
            group_set = set([self.operations[i][-1]['name'] for i in group])
            for i in range(1, len(group)):
                first_operation_len = np.shape(self.operations[group[0]][1])[1] if len(np.shape(self.operations[group[0]][1])) > 1 else len(self.operations[group[0]][1])
                next_operation_len = np.shape(self.operations[group[i]][1])[1] if len(np.shape(self.operations[group[i]][1])) > 1 else len(self.operations[group[i]][1])
                if first_operation_len != next_operation_len:
                    raise Exception('Operations in a group {} have different length and cannot be coupled'.format(group))
            if len(group_set) != 1:
                raise Exception('\033[1m' + 'You cannot couple parameters with a different name. Change the \'name\' of the coupled operations to the same value.'
                      +'\033[0m')
                
    def share_operations(self, shared_operations_dict, sharing_mode='same'):
        """
        Share parameter values across multiple operations to optimize QM memory usage.
        
        This method allows different pulse operations to reuse the same swept values,
        reducing the number of QUA variables that need to be declared. The QUA program
        will execute these operations with the same or inverse parameter values.
        This is useful for memory-constrained scenarios where multiple pulse amplitudes
        or frequencies follow identical sweep patterns.
        
        :param shared_operations_dict: Groups of operation indices to share. Each sublist 
        contains indices of operations that should share sweep values. The first operation 
        in each group serves as the reference.
                
        :param sharing_mode: How shared values are applied:
                - 'same': All operations use identical values from the shared sweep.
                         Example: if sweep is [1, 2, 3], both operations use [1, 2, 3].
                         
                - 'opposite': Second and subsequent operations apply opposite sign.
                             Example: if sweep is [1, 2, 3], first uses [1, 2, 3],
                             others use [-1, -2, -3]. 
        :type sharing_mode: str
        
        """
        # no user protection for now
        for group_idx_shared, group in enumerate(shared_operations_dict):
            self.shared_operations_dict.update({group_idx_shared: {'indices': group, 'tracked': False, 'mode': sharing_mode}})
            group_set = set([self.operations[i][-1]['name'] for i in group])
            if len(group_set) != 1:
                raise Exception('\033[1m' + 'You cannot share parameters with a different name. Change the \'name\' of the shared operations to the same value.'
                      +'\033[0m')
        
    def get_program(self, **kwargs):
        """
        Generates the QUA program based on the sequence of operations

        :returns: qua.program
        
        """
        
        averages = kwargs['averages']

        with qua.program() as program:
            N = qua.declare(int) 
            delay_readout = qua.declare(int)
            IQ = IQStreamsBuffer(self.readouts)
            St = SingleShotBuffer(self.readouts) if self.single_shot else None
            self.recursive_operation_manager = RecursivePulseManager(self.operations, self.qm_instance, IQ, St, self.readouts, **kwargs)
            self.recursive_operation_manager.shared_operations_dict = self.shared_operations_dict
            self.recursive_operation_manager.coupled_operations_list = self.coupled_operations_list
            self.recursive_operation_manager.define_qua_variables(self.operations)
            self.recursive_operation_manager.define_qua_loops()#self.coupled_operations_list)
            with qua.for_(N, 0, N < int(averages), N + 1):  
                self.recursive_operation_manager.iterate_over_operations()
            with qua.stream_processing():
                for ro_name in self.readouts:
                    if self.single_shot:
                        St.state_stream[ro_name].boolean_to_int().buffer(self.size_measurement).average().save("P{}".format(ro_name))
                        #St.state_stream[ro_name].boolean_to_int().buffer(self.size_measurement).save_all("P{}".format(ro_name))
                    else:
                        IQ.I_stream[ro_name].buffer(self.size_measurement).average().save("I{}".format(ro_name))
                        IQ.Q_stream[ro_name].buffer(self.size_measurement).average().save("Q{}".format(ro_name))

        return program

class Wigner(SimplifiedComplexSequence):
    """
    Specialised sequence subclass for Wigner tomography.

    Extends SimplifiedComplexSequence to configure an additional Wigner sweep over IQ space.
    Handles mapping of complex IQ points, optional rotation and offset corrections, and
    measurement operation updates.

    For the measurements of the Wigner function on the phase space grid, pass 'name': 'IQ_space'
    in the metadata for displacement operation. For measurements at specific phase space points, 
    pass 'name': 'IQ_space_samples' in the metadata for displacement operation.

    """
    
    def __init__(self, qm_instance, measurement_operations, wigner_operations, 
                 shared_operations_metadata = {}, metadata = {}):
        
        metadata_to_init = deepcopy(metadata)
        metadata_to_init.update({'operations': check_json_compatibility(measurement_operations), 
                                'wigner_operations': check_json_compatibility(wigner_operations)})
        super().__init__(qm_instance, measurement_operations, metadata = metadata_to_init)
        self.wigner_operations = wigner_operations
        self.measurement_operations = measurement_operations
        self.operations = deepcopy(measurement_operations)
        self.define_readouts(wigner_operations)
        self.format_check = False
        for  pulse, value, element, pulse_metadata in self.wigner_operations:
            name = pulse_metadata['name'] if 'name' in pulse_metadata.keys() else ''
            if name == 'IQ_space':
                self.get_wigner_map_points(-value[0], -value[1])
                self.format_check = True
                #metadata.update({'I': value[0], 'Q': value[1]})
                if 'IQ_corrections' in metadata.keys():
                    angle = metadata['IQ_corrections']['angle'] if 'angle' in metadata['IQ_corrections'].keys() else 0
                    offset_I = metadata['IQ_corrections']['offset_I'] if 'offset_I' in metadata['IQ_corrections'].keys() else 0
                    offset_Q = metadata['IQ_corrections']['offset_Q'] if 'offset_Q' in metadata['IQ_corrections'].keys() else 0
                    self.correct_rotations_and_offsets(angle, offset_I, offset_Q)
                self.operations.append(tuple([pulse, self.wigner_IQ, element, pulse_metadata]))
            elif name == 'IQ_space_samples':
                self.format_check = True
                self.wigner_I, self.wigner_Q = -value[0], -value[1]
                self.wigner_IQ = self.wigner_I + 1j*self.wigner_Q
                if 'IQ_corrections' in metadata.keys():
                    angle = metadata['IQ_corrections']['angle'] if 'angle' in metadata['IQ_corrections'].keys() else 0
                    offset_I = metadata['IQ_corrections']['offset_I'] if 'offset_I' in metadata['IQ_corrections'].keys() else 0
                    offset_Q = metadata['IQ_corrections']['offset_Q'] if 'offset_Q' in metadata['IQ_corrections'].keys() else 0
                    wigner_IQ_rot = np.array([np.cos(angle)*self.wigner_I[i] - np.sin(angle)*self.wigner_Q[i] + \
                                                   1j*(np.sin(angle)*self.wigner_I[i] + np.cos(angle)*self.wigner_Q[i]) \
                                      for i in range(len(self.wigner_IQ))])
                    self.wigner_IQ = wigner_IQ_rot - offset_I - 1j*offset_Q
                self.operations.append(tuple([pulse, self.wigner_IQ, element, pulse_metadata]))
            else:
                self.operations.append(tuple([pulse, value, element, pulse_metadata]))
        if not self.format_check:
            raise Exception('Wigner requires the parameter IQ_space in the wigner_operations list')
        self.share_operations(shared_operations_metadata)

    def get_wigner_map_points(self, I, Q):
        """
        Generate a flattened IQ grid for Wigner tomography.

        :param I: In-phase coordinate values
        :type I: array-like
        :param Q: Quadrature coordinate values
        :type Q: array-like
        
        """
        self.wigner_I, self.wigner_Q = np.meshgrid(I, Q)
        self.wigner_IQ = (self.wigner_I + 1j*self.wigner_Q).ravel('F')

    def correct_rotations_and_offsets(self, angle = 0, offset_I = 0, offset_Q = 0):
        """
        Apply rotation and offset corrections to the Wigner IQ grid.

        This is useful for calibration of IQ measurement axes before generating the
        final complex sweep values.

        :param angle: rotation angle in radians
        :type angle: float
        :param offset_I: offset along Re[\beta] (I) axis
        :type offset_I: float
        :param offset_Q: offset along Im[\beta] (Q) axis
        :type offset_Q: float
        """
        wigner_I_rot = np.zeros(np.shape(self.wigner_I))
        wigner_Q_rot = np.zeros(np.shape(self.wigner_Q))
        for i in range(np.shape(self.wigner_I)[0]):
            for j in range(np.shape(self.wigner_I)[1]):
                wigner_I_rot[i][j] = np.cos(angle)*self.wigner_I[i][j] - np.sin(angle)*self.wigner_Q[i][j]
                wigner_Q_rot[i][j] = np.sin(angle)*self.wigner_I[i][j] + np.cos(angle)*self.wigner_Q[i][j]
        self.wigner_IQ = (wigner_I_rot - offset_I + 1j*(wigner_Q_rot - offset_Q)).ravel('F')

    def operations_for_experiment_class(self):
        """
        Convert Wigner-specific operations into Experiment class parameter operations.

        :returns: sequence of operations
        :rtype: list of tuples

        """
        my_operations = []
        for pulse, value, element, metadata in self.wigner_operations:
            name = metadata['name'] if 'name' in metadata.keys() else ''
            if name == 'IQ_space':
                my_operations.append(tuple([pulse, value[0], element, {'name': 'wigner_I'}]))
                my_operations.append(tuple([pulse, value[1], element, {'name': 'wigner_Q'}]))
            elif name == 'IQ_space_samples':
                my_operations.append(tuple([pulse, np.array(value[0]) + 1j*np.array(value[1]), element, {'name': 'IQ_space_samples'}]))
            else:
                my_operations.append(tuple([pulse, value, element, {'name': name}]))
        return my_operations

    def get_parameters(self):
        return super().get_parameters(self.measurement_operations + self.operations_for_experiment_class())
    
    def update_sequence_operations(self, new_measurement_operations):
        """
        Update sequence operations (for example, cat state creation sequence)

        """
        self.measurement_operations = new_measurement_operations
        for i, (pulse, value, element, pulse_metadata) in enumerate(self.measurement_operations):
            self.operations[i] = tuple([pulse, value, element, pulse_metadata])
    
    def update_measurement_operations(self, sequence_operations, wigner_operations, metadata = {}):
        """
        Update Wigner measurement operations (for exampple, when we need to pass new measurement points)

        """
        # Warning: it is supposed that you change amp/phase within the meas sequence, not the operations itself!
        # Otherwise the conflict may arise
        self.measurement_operations = sequence_operations
        self.wigner_operations = wigner_operations
        for i, (pulse, value, element, pulse_metadata) in enumerate(self.measurement_operations + self.wigner_operations):
            name = pulse_metadata['name'] if 'name' in pulse_metadata.keys() else ''
            if name == 'IQ_space_samples':
                self.format_check = True
                self.wigner_I, self.wigner_Q = -value[0], -value[1]
                self.wigner_IQ = self.wigner_I + 1j*self.wigner_Q
                if 'IQ_corrections' in metadata.keys():
                    angle = metadata['IQ_corrections']['angle'] if 'angle' in metadata['IQ_corrections'].keys() else 0
                    offset_I = metadata['IQ_corrections']['offset_I'] if 'offset_I' in metadata['IQ_corrections'].keys() else 0
                    offset_Q = metadata['IQ_corrections']['offset_Q'] if 'offset_Q' in metadata['IQ_corrections'].keys() else 0
                    wigner_IQ_rot = np.array([np.cos(angle)*self.wigner_I[i] - np.sin(angle)*self.wigner_Q[i] + \
                                                   1j*(np.sin(angle)*self.wigner_I[i] + np.cos(angle)*self.wigner_Q[i]) \
                                      for i in range(len(self.wigner_IQ))])
                    self.wigner_IQ = wigner_IQ_rot - offset_I - 1j*offset_Q
                self.operations[i] = tuple([pulse, self.wigner_IQ, element, pulse_metadata])
            else:
                self.operations[i] = tuple([pulse, value, element, pulse_metadata])

        for group_idx in self.shared_operations_dict.keys():
            self.shared_operations_dict[group_idx]['tracked'] = False
    
