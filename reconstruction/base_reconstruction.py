""" 
Author: 
    Vasilisa Usova

"""

import matplotlib.pyplot as plt
from multiprocessing import Manager
from threading  import Thread
from queue import Queue
import numpy as np
from time import time
from core.bootstrapping import Bootstrapping
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from IPython.display import display

class BaseReconstructor():
    """
    Base Reconstructor class

    """
    
    def __init__(self, sampler, **kwargs):
        """
        :param sampler: Bootstrapping class instance. Creates a set of bootstrapped datasets and performes optimisation of N models in parallel.
        Returns the next phase space points for the measurement.
        :type sampler: Bootstrapping
        """

        self.fig, self.axs = None, None
        if 'exit_conditions' in kwargs.keys():
            self.exit_conditions = kwargs['exit_conditions']
        else:
            self.exit_conditions = {'fidelity_threshold': 0.2, 'min_number_of_iterations': 25, 'max_number_of_iterations': 60}
        self.init_points = kwargs['initial_points'] if'initial_points' in kwargs.keys() else 40
        self.reinitialise(sampler)

    def reinitialise(self, sampler: Bootstrapping):
        """
        Clear all the previous reconstruction parameters and metrics before starting the new reconstruction
        """
        self.fig, self.axs = None, None
        self.measurements_I = []
        self.measurements_Q = []
        self.times = {'SamplingTime': [], 'MeasTime': [], 'ReconstrTime': [], 'Total': [], 'BootstrTime': [], 'RejTime': []}
        self.entropy = []
        self.mean_std = []
        self.int_std = []
        self.reconstruction_params = []
        self.bootstrap_params = []
        self.bootstrapped_estimates = []
        self.sampler = sampler

    def notify_with_batch(self, x_batch: np.ndarray, y_batch: np.ndarray, p_batch: np.ndarray):
        """
        Save the new measured values 
        :param x_batch: batch of coordinates in phase space along Re[beta] axis
        :type x_batch: np.ndarray
        :param y_batch: batch of coordinates in phase space along Im[beta] axis
        :type y_batch: np.ndarray
        :param p_batch: corresponding Wigner function value
        :type x_batch: np.ndarray

        """
        for (x, y, p) in zip(x_batch, y_batch, p_batch):
            self.sampler.notify(x, y, p)
    
    def measure_points(self, *args, **kwargs):
        raise NotImplementedError('Should be implemented in the subclass.')
    
    def sample_points(self, reconstruction_index: int, bootstrappers: list, bootstrapped_estimates: list):
        """
        Sample new measurement points. If there are less then 40 measured points so far,
        sample from the model, otherwise sample by using bootstrapped models.
        :param reconstruction_index: iteration number of the reconstruction algorithm
        :type reconstruction_index: int
        :param bootstrappers: list of bootstrapped models
        :type bootstrappers: list
        :param bootstrapped_estimates: list of estimators estimated using bootstrapped models
        :type bootstrapped_estimates: list
        """
        x_batch, y_batch = [], []
        t1 = time()
        if reconstruction_index*self.sampler.batch_size <= self.init_points:
            x_batch, y_batch = self.sampler.sampling_from_distribution()
            self.sampler.optimize()
            entropy, mean_std, int_std, bootstr_time, rej_time = np.nan, np.nan, np.nan, np.nan, np.nan
        else:
            bootstrappers[:] = []
            bootstrapped_estimates[:] = []
            x_batch, y_batch, entropy, mean_std, int_std, bootstr_time, rej_time = self.sampler.get_bootstrapping_measurement(True, bootstrappers, bootstrapped_estimates)
        self.entropy.append(entropy)
        self.mean_std.append(mean_std)
        self.int_std.append(int_std)
        self.queue.put((x_batch, y_batch))
        self.sampling_time = time() - t1
        self.times['BootstrTime'].append(bootstr_time)
        self.times['RejTime'].append(rej_time)

    def run(self, threshold = 0.1, **kwargs):
        """
        Runs the reconstruction algorithm by performing measurement and sampling in two threads.
        
        :param threshold: threshold value for a deviatiob between models, integrated over phase space.
        The reconstruction exists one the integrated deviation is below threshold value.
        :type threshold: float
        :param kwargs: Optional keyword arguments:
            * ``metadata``: measurement metadata (dict)
            * ``fidelity_func``: function used to calculate fidelity (callable)
            * ``plot_steps``: plot each reconstruction sterp. Warning: plotting "live" adds latency.
            If 'plotly', uses interactive plotly backend. If 'matplotlib', produces a new plot
            with matplotlib for each step.
            * ``plot_final``: plot the final reconstruction result
        :type kwargs: dict

        """
        self.metadata = kwargs['metadata'] if 'metadata' in kwargs.keys() else {}
        self.queue = Queue()
        self.queue.put((np.zeros(self.sampler.batch_size), np.zeros(self.sampler.batch_size)))
        reconstruction_index = 0
        with Manager() as manager:
            bootstrappers = manager.list()
            bootstrapped_estimates = manager.list()
            for reconstruction_index in range(self.exit_conditions['max_number_of_iterations']):
                t1 = time()
                if reconstruction_index > self.exit_conditions['min_number_of_iterations']:
                    if (self.int_std[-1] < threshold):
                        break
                if (reconstruction_index == self.exit_conditions['min_number_of_iterations']) and (kwargs['fidelity_func'](self.sampler) > self.exit_conditions['fidelity_threshold']):
                    print('F after min number of it: ', kwargs['fidelity_func'](self.sampler), 'F threshold: ', self.exit_conditions['fidelity_threshold'])
                    break
                (x_batch, y_batch) = self.queue.get()
                thread1 = Thread(target = self.measure_points, args = (reconstruction_index, x_batch, y_batch, kwargs))
                thread2 = Thread(target = self.sample_points, args = (reconstruction_index, bootstrappers, bootstrapped_estimates))
                thread1.start()
                thread2.start()
                thread1.join()
                thread2.join()
                if reconstruction_index > 0:
                    self.notify_with_batch(x_batch, y_batch, self.current_I_measurement)

                self.times['SamplingTime'].append(self.sampling_time)
                self.times['MeasTime'].append(self.meas_time)
                self.times['Total'].append(time() - t1)
                self.reconstruction_params.append(list(self.sampler._bo.parameters))
                self.bootstrap_params.append([b.get_parameters().tolist() for b in bootstrappers])
                self.bootstrapped_estimates.append(list(bootstrapped_estimates))
                if 'plot_steps' in kwargs.keys():
                    if kwargs['plot_steps'] == 'plotly':
                        if self.fig:
                            self.update_plot()
                        else:
                            self.init_plot()
                    elif kwargs['plot_steps'] == 'matplotlib':
                        self.plot_meas_vs_prediction()
                    elif kwargs['plot_steps'] == 'none':
                        continue
                    else:
                        raise Exception('You can use only dash (interactive updates) or matplotlib backends')
        if 'plot_final' in kwargs.keys():
            if kwargs['plot_final']:
                self.plot_meas_vs_prediction()

    def plot_meas_vs_prediction(self):
        """
        Matplotlib figure
        
        """
        self.fig, self.axs = plt.subplots(1, 2, layout = 'constrained', figsize = (4, 2), sharex = True, sharey = True)
        self.axs[0].scatter(self.sampler._bo.X, self.sampler._bo.Y, c = self.sampler._bo.P,
                            cmap='RdBu_r', vmin = -2/np.pi, vmax = 2/np.pi, s = 1)
        self.axs[0].set_title("Measurements", fontsize = 8)
        self.axs[0].tick_params(labelsize = 6)
        self.axs[0].set_aspect('equal')
        self.axs[0].set_ylim((-3, 3))
        wigner_axis_I, wigner_axis_Q = np.linspace(-5, 5, 301), np.linspace(-3, 3, 151)
        W_map = self.sampler._bo.model.get_density(*np.meshgrid(wigner_axis_I, wigner_axis_Q)) 
        pcm = self.axs[1].contourf(wigner_axis_I, wigner_axis_Q, W_map, levels=100, cmap='RdBu_r', vmin = -2/np.pi, vmax = 2/np.pi)
        cbar = self.fig.colorbar(pcm, ax=self.axs[1], fraction=0.03, pad=0.04)
        cbar.ax.tick_params(labelsize=6)
        self.axs[1].set_title("Prediction", fontsize = 8)
        self.axs[1].set_aspect('equal')
        self.axs[1].tick_params(labelsize = 6)
        plt.show()  

    def init_plot(self):
        """
        Initalise plotly figure

        """

        self.plot_wigner_axis_I = np.linspace(-5, 5, 301)
        self.plot_wigner_axis_Q = np.linspace(-3, 3, 151)
        W_map = self.sampler._bo.model.get_density(*np.meshgrid(self.plot_wigner_axis_I, self.plot_wigner_axis_Q))

        self.fig = go.FigureWidget(
            make_subplots(
                rows=1,
                cols=2,
                subplot_titles=("Measurements", "Prediction")
            )
        )

        # Scatter
        self.fig.add_trace(
            go.Scattergl(
                x=self.sampler._bo.X,
                y=self.sampler._bo.Y,
                mode="markers",
                marker=dict(
                    color=self.sampler._bo.P,
                    colorscale="RdBu_r",
                    cmin=-2/np.pi,
                    cmax=2/np.pi,
                    size=6,
                    colorbar=dict(title = 'W')
                ),
                showlegend=False
            ),
            row=1,
            col=1
        )

        # Heatmap
        self.fig.add_trace(
            go.Heatmap(
                z=W_map,
                x=self.plot_wigner_axis_I,
                y=self.plot_wigner_axis_Q,
                colorscale="RdBu_r",
                zmin=-2/np.pi,
                zmax=2/np.pi,
                showscale=False
            ),
            row=1,
            col=2
        )

        self.fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", width=800, height=350,)
        self.fig.update_xaxes(range=[np.min(self.plot_wigner_axis_I), np.max(self.plot_wigner_axis_I)], showline=True, linecolor="black", linewidth=1, mirror=True, row=1, col=1, )
        self.fig.update_yaxes(range=[np.min(self.plot_wigner_axis_Q), np.max(self.plot_wigner_axis_Q)], showline=True, linecolor="black", linewidth=1, scaleanchor="x", mirror=True, row=1, col=1)
        self.fig.update_xaxes(range=[np.min(self.plot_wigner_axis_I), np.max(self.plot_wigner_axis_I)], showline=True, linecolor="black", linewidth=1, mirror=True, row=1, col=2)
        self.fig.update_yaxes(range=[np.min(self.plot_wigner_axis_Q), np.max(self.plot_wigner_axis_Q)], showline=True, linecolor="black", linewidth=1, scaleanchor="x2", mirror=True, row=1, col=2)
        display(self.fig)

    def update_plot(self):
        """
        Update plotly figure

        """

        W_map = self.sampler._bo.model.get_density(*np.meshgrid(self.plot_wigner_axis_I, self.plot_wigner_axis_Q))

        with self.fig.batch_update():

            # Scatter trace
            self.fig.data[0].x = self.sampler._bo.X
            self.fig.data[0].y = self.sampler._bo.Y
            self.fig.data[0].marker.color = self.sampler._bo.P

            # Heatmap trace
            self.fig.data[1].z = W_map
        

    def get_reconstruction_data(self):
        return self.sampler._bo.X, self.sampler._bo.Y, self.sampler._bo.P