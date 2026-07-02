"""
Author:
    Romain Albert

Lightweight data handling utilities for QM measurements.

This module defines minimal Parameter, Measurement, and DataSet classes used by the
quantum measurement and reconstruction pipeline. It provides lightweight storage,
axis bookkeeping, and dataset fusion support without depending on a larger external
measurement framework.

Classes:
    Parameter: Named parameter with data, unit, and metadata.
    Measurement: Measurement result with axis labels for multidimensional data.
    DataSet: Container for parameters, measurements, and metadata.
"""

import numpy as np


class Parameter:
    """
    Represents a named sweep parameter.

    Attributes:
        name (str): Parameter name.
        data (np.ndarray): Parameter values.
        unit (str): Parameter unit.
        metadata (dict): JSON-compatible additional metadata.

    """

    def __init__(self, name, data, unit, metadata=None):
        """
        Initialise a Parameter.

        :param name: parameter name
        :type name: str
        :param data: parameter values
        :type data: array-like
        :param unit: unit string for the parameter
        :type unit: str
        :param metadata (optional): JSON-compatible metadata
        :type metadata: dict

        """
        self.name = name
        self.data = np.asarray(data)
        self.unit = unit
        self.metadata = metadata if metadata is not None else {}


class Measurement:
    """
    Represents a measurement result with named axes.

    A measurement stores a NumPy array and an axis label list to record which
    parameter corresponds to each data dimension.

    Attributes:
        name (str): Measurement name.
        data (np.ndarray): Measurement values.
        unit (str): Measurement unit.
        axis_label (list): Ordered parameter names for each data axis.
        metadata (dict): JSON-compatible additional metadata.

    """

    def __init__(self, name, data, unit, axis_label, metadata=None):
        """
        Initialise a Measurement.

        :param name: measurement name
        :type name: str
        :param data: measurement data array
        :type data: array-like
        :param unit: measurement unit
        :type unit: str
        :param axis_label: list of axis names, one per dimension of data
        :type axis_label: list
        :param metadata (optional): JSON-compatible metadata
        :type metadata: dict

        """
        self.name = name
        self.data = np.asarray(data)
        self.unit = unit
        self.axis_label = axis_label
        self.metadata = metadata if metadata is not None else {}

    def first_axis(self, name_parameters):
        """
        Move selected parameter axes to the front.

        Reorders the measurement data so that the axes named in name_parameters
        appear first in the returned data array. All other axes preserve their
        relative order.

        :param name_parameters: ordered list of parameter names to move to the front
        :type name_parameters: list
        :returns: measurement after reordering
        :rtype: Self 

        """
        effective_parameters = [par for par in name_parameters if par in self.axis_label and par != '']
        if len(effective_parameters) != len(set(effective_parameters)):
            raise ValueError('You are trying to change the axis order with at least twice the same parameter.')

        updated_axis_label = effective_parameters + [par for par in self.axis_label if par not in effective_parameters]
        source_axis = [self.axis_label.index(par) for par in updated_axis_label]
        source_axis = np.asarray(source_axis, dtype=np.int64)
        destination_axis = np.arange(len(self.axis_label), dtype=np.int64)

        self.axis_label = updated_axis_label
        self.data = np.moveaxis(self.data, source_axis, destination_axis)
        return self

    def last_axis(self, name_parameters):
        """
        Move selected parameter axes to the end.

        This is a convenience wrapper around first_axis() that places the
        requested axes at the end of the data array.

        :param name_parameters: ordered list of parameter names to move to the end;
        :type name_parameters: list

        :returns: measurement after reordering
        :rtype: Self 

        """
        first_axis = [par for par in self.axis_label if par not in name_parameters] + name_parameters[::-1]
        return self.first_axis(first_axis)


class DataSet:
    """
    Container for a set of parameters and measurements.

    DataSet stores parameter definitions and measurement objects together with
    optional dataset-level metadata.

    Attributes:
        parameters (dict): Mapping from parameter name to Parameter object.
        measurements (dict): Mapping from measurement name to Measurement object.
        metadata (dict): JSON-compatible metadata for the full dataset.
    """

    def __init__(self, parameters=None, measurements=None, metadata=None):
        """
        Initialise a DataSet.

        :param parameters (optional): initial parameter mapping
        :type parameters: dict
        :param measurements (optional): initial measurement mapping
        :type measurements: dict
        :param metadata (optional): dataset-level metadata
        :type metadata: dict

        """
        self.parameters = parameters if parameters is not None else {}
        self.measurements = measurements if measurements is not None else {}
        self.metadata = metadata if metadata is not None else {}

    def add_parameter(self, name, data, unit=None, metadata=None):
        """
        Add a new parameter to the dataset.

        :param name: parameter name
        :type name: str
        :param data (array-like): parameter values
        :type data: array-like
        :param unit (optional): parameter unit
        :type unit: str
        :param metadata (optional): JSON-compatible metadata
        :type metadata: dict

        """
        if name in self.parameters:
            raise ValueError('The name %s for the parameter is already used in the dataset.' % name)
        self.parameters[name] = Parameter(name, data, unit, metadata)

    def add_measurement(self, name, data, unit, axis_label, metadata=None):
        """
        Add a new measurement to the dataset.

        :param name: measurement name
        :type name: str
        :param data : measurement data array
        :type data: array-like
        :param unit: measurement unit
        :type unit: str
        :param axis_label: list of axis names, one per dimension of data
        :type axis_label: list
        :param metadata (optional): JSON-compatible metadata
        :type metadata: dict

        """
        if name in self.measurements:
            raise ValueError('The name %s for the measurement is already used in the dataset.' % name)
        self.measurements[name] = Measurement(name, data, unit, axis_label, metadata)

    def axis_sanity_check(self, name_parameters=None):
        """
        Validate that parameter names exist and are not duplicated.

        :param name_parameters (optional): Parameter names to validate
        :type name_parameters: list or str

        """
        if name_parameters is None:
            name_parameters = []
        if isinstance(name_parameters, str):
            name_parameters = [name_parameters]
        if len(name_parameters) != len(set(name_parameters)):
            raise ValueError('You have twice the same parameter in name_parameters.')
        for par in name_parameters:
            if par not in self.parameters:
                raise ValueError('%s is not a parameter of the dataset.' % par)

    def first_axis(self, name_parameters):
        """
        Reorder all measurements so selected parameters appear first.

        :param name_parameters: parameter names to move to the front of each measurement axis order
        :type name_parameters: list

        """
        self.axis_sanity_check(name_parameters)
        for meas in self.measurements.values():
            meas.first_axis(name_parameters)

    def last_axis(self, name_parameters):
        """
        Reorder all measurements so selected parameters appear last.

        :param name_parameters: Parameter names to move to the end of each measurement axis order
        :type name_parameters: list

        """
        self.axis_sanity_check(name_parameters)
        for meas in self.measurements.values():
            meas.last_axis(name_parameters)

    def fuse_another_dataset(self, dataset, prefix='', suffix=''):
        """
        Merge another DataSet into this one.

        :param dataset: dataset to fuse into this dataset
        :type dataset: Dataset
        :parm prefix (optional): prefix to apply to all fused parameter and measurement name
        :type prefix: str
        :param suffix (optional): Suffix to apply to all fused parameter and measurement names
        :type suffix: str

        :returns: dataset after fusing
        :rtype: Self

        """
        if dataset.parameters:
            for par in dataset.parameters.values():
                if par.name in self.parameters:
                    raise AttributeError('The same parameters exist in both dataset you are trying to fuse.')
                self.parameters[prefix + par.name + suffix] = Parameter(prefix + par.name + suffix,
                                                                      par.data,
                                                                      par.unit,
                                                                      par.metadata)
        for meas in dataset.measurements.values():
            if meas.name in self.measurements:
                raise AttributeError('The same parameters exist in both dataset you are trying to fuse.')
            self.measurements[prefix + meas.name + suffix] = Measurement(prefix + meas.name + suffix,
                                                                         meas.data,
                                                                         meas.unit,
                                                                         meas.axis_label,
                                                                         meas.metadata)
        if suffix != '' or prefix != '':
            self.metadata[suffix + prefix] = dataset.metadata
        else:
            for key, value in dataset.metadata.items():
                self.metadata[key] = value
        return self