""" 
Author: 
    Romain Albert

"""

import os.path
import h5py
from qm_measurements.simplified_measurement_base import Parameter, Measurement, DataSet
import numpy as np
import json

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super(NpEncoder, self).default(obj)

class HDF5Saver(h5py.File):
    """Save a Dataset in HDF5 format using h5py.
    
    If a measurement of the dataset are full (same shape than define through its
    parameters), then its data is directly save. Otherwise, the data needs to be
    saved through calling the instance for each parameter together.

    Parameters
    -----------
    fname : str
        Path and name of the hdf5 file
    dataset : DataSet instance (from DataHandling.core)
        Dataset to create the file.

    """
    
    def __init__(self, fname, dataset):

        # Create filepath if it does not yet exist
        # Split fname in folder and filename
        path = os.path.split(fname)

        if not os.path.exists(path[0]) and path[0]:
            os.makedirs(path[0])

        
        super().__init__(fname, mode='w-', libver='latest')
        self.swmr_mode = True # Allow to read the file when it is being written.

        self.parameters = self.create_group('Parameters')

        self.shape = {parameter.name: len(parameter.data) for parameter in dataset.parameters.values()}

        self.check_size(dataset)

        for parameter in dataset.parameters.values():
            #print(parameter.name, parameter.data)
            to_pass = parameter.data if type(parameter.data[0]) not in {str, np.str_} else [p.encode('ascii') for p in parameter.data]
            #print(to_pass, type(to_pass[0]))
            parameter_data_set = self.parameters.create_dataset(parameter.name, 
                                                                data=to_pass)#parameter.data)
            parameter_data_set.attrs['Unit'] = parameter.unit
            parameter_data_set.attrs['metadata'] = json.dumps(parameter.metadata, cls=NpEncoder)

        self.measurements = self.create_group('Measurements')

        for measurement in dataset.measurements.values():
            ## In case the measurement is already filled, we directly save it, otherwise we create an
            ## empty dataset to store the data during the measurement
            shape = tuple(self.shape[parameter] for parameter in measurement.axis_label)
            if shape == measurement.data.shape:
                measurement_data_set = self.measurements.create_dataset(measurement.name, 
                                                                        data=measurement.data)
            else:
                measurement_data_set = self.measurements.create_dataset(measurement.name, 
                                                                        shape, 
                                                                        dtype=measurement.data.dtype)
            measurement_data_set.attrs['Unit'] = measurement.unit
            #measurement_data_set.attrs['metadata'] = json.dumps([measurement.metadata], cls=NpEncoder) will be added in call()
            
            for i, parameter in enumerate(measurement.axis_label):
                measurement_data_set.dims[i].label = parameter
                
        self.attrs['metadata'] = json.dumps(dataset.metadata, cls=NpEncoder)
        
        self.flush()

    def check_size(self, dataset):
        """
        Verify that the size of data in the dataset is not bigger than the limit fixed. If it is
        bigger, it will generate a warning message which has to be answer in order to continue.

        Notice that it does not take into account the size of the metadata.
        """

        size = 0

        # Computation for parameters are simple as they must be defined at the creation of the 
        # file for simplicity.
        for parameter in dataset.parameters.values():
            size += parameter.data.nbytes

        # Iy is more complicate for measurements as they are not necessary initialized at the
        # creation of the file and have to deduce thir size from datatype and shape.
        for measurement in dataset.measurements.values():
            shape = np.array([self.shape[parameter] for parameter in measurement.axis_label], dtype=np.int64)
            size += np.prod(shape)*measurement.data.dtype.itemsize

        def format(size):
            if size < 1024:
                return '%.0f B'%size
            elif size < 1024*1024:
                return '%.1f kB'%(size/1024)
            elif size < 1024*1024*1024:
                return '%.1f MB'%(size/(1024*1024))
            else:
                return '%.1f GB'%(size/(1024*1024*1024))

        print('The file size will be approximately: '+format(size))
        if size > 1024*1024*1024:
            response = input('The file size is over 1GB, do you want to continue? [yes/no]')
            if response != 'yes':
                raise IOError('File too big.')

    def __call__(self, indexes, dataset):
        for measurement in dataset.measurements.values():
            self.measurements[measurement.name][indexes] = measurement.data
            current_metadata = json.loads(self.measurements[measurement.name].attrs.get('metadata')) if 'metadata' in self.measurements[measurement.name].attrs else []
            self.measurements[measurement.name].attrs['metadata'] = json.dumps(current_metadata + [dataset.measurements[measurement.name].metadata], cls=NpEncoder)
        self.flush()
    

class HDF5Loader(h5py.File):
    """Load an HDF5 file to a Dataset

    Parameters
    -----------
    fname : str
        Path and name of the hdf5 file
        
    Not extremely useful for the moment, but will be used to reload file as the measurement 
    is being done.
    """
    
    def __init__(self, fname):


        super().__init__(fname, mode='r', libver='latest', swmr=True)
        
    def load_parameters(self):
        self.list_parameter = {}
        for name, parameter in self['Parameters'].items():
            try:
                metadata = json.loads(parameter.attrs['metadata'])
            except json.JSONDecodeError:
                metadata = {}

            self.list_parameter[name] = Parameter(name, 
                                            parameter[()], 
                                            parameter.attrs['Unit'], 
                                            metadata)
    
    def load_measurements(self):
        self.list_measurement = {}
        for name, measurement in self['Measurements'].items():
            try:
                metadata = json.loads(measurement.attrs['metadata'])
            except json.JSONDecodeError:
                metadata = {}
            self.list_measurement[name] = Measurement(name, 
                                                        measurement[()], 
                                                        measurement.attrs['Unit'], 
                                                        [dim.label for dim in measurement.dims],
                                                        metadata)

    def load_empty_measurements(self):
        # Load the measurement properties: dtype, units, metadata and indexing but does not actually 
        # load the data of the measurement and the shape.
        self.list_measurement = {}
        for name, measurement in self['Measurements'].items():
            try:
                metadata = json.loads(measurement.attrs['metadata'])
            except json.JSONDecodeError:
                metadata = {}
            self.list_measurement[name] = Measurement(name, 
                                                        np.zeros((1), dtype=measurement.dtype), 
                                                        measurement.attrs['Unit'], 
                                                        [dim.label for dim in measurement.dims],
                                                        metadata)

    def load_metadata(self):
        try:
            self.metadata = json.loads(self.attrs['metadata'])
        except json.JSONDecodeError:
            self.metadata = {}

    def get_dataset_empty_measurements(self):
        self.load_parameters()
        self.load_empty_measurements()
        self.load_metadata()
        return DataSet(self.list_parameter, self.list_measurement, self.metadata)

    def get_dataset(self):
        self.load_parameters()
        self.load_measurements()
        self.load_metadata()
        return DataSet(self.list_parameter, self.list_measurement, self.metadata)
        
    def reload(self):
        # Keep for compatibility
        pass
