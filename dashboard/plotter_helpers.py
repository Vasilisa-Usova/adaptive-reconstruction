from plotly.colors import sample_colorscale

def quantile_helper(fig, x_data, y_data, row, col, map = 'greens'):
    quantiles_to_compute = [5, 25, 40, 60, 75, 95]
    quantiles_to_compute =  [0.13, 2.28, 15.87, 84.13, 97.72, 99.87]
    quantiles = np.percentile(y_data, quantiles_to_compute, axis = 0)
    quantiles = quantiles.tolist()
    if map == 'blues':
        dark = sample_colorscale('blues', 0.8)[0]
        mid = sample_colorscale('blues', 0.5)[0]
        light = sample_colorscale('blues', 0.3)[0]
    elif map == 'greens':
        dark = sample_colorscale('greens', 0.8)[0]
        mid = sample_colorscale('greens', 0.5)[0]
        light = sample_colorscale('greens', 0.3)[0]
    else:
        raise Exception('There are two colorscales available: blues and greens')

    colors = [light, mid, dark, mid, light]
   
    for i in range(len(quantiles) - 1):
            fig.add_trace(go.Scatter(
                x=x_data,
                y=quantiles[i],
                mode='lines',
                line=dict(width=0),
                showlegend=False
            ), row=row, col=col)

            fig.add_trace(go.Scatter(
                x=x_data,
                y=quantiles[i+1],
                mode='lines',
                fill='tonexty',  # fills to previous trace
                fillcolor=colors[i],
                line=dict(width=0),
                name='Quantile band'
            ), row=row, col=col)
            #ax.fill_between(
            #    x_data, 
            #    quantiles[i], # lower bound
            #    quantiles[i+1], # upper bound
            #    color=colors[i],
            #    alpha = 0.9
            #)

import numpy as np
import plotly.graph_objects as go

def one_column_helper_ratios_plotly(fig, points, iterations, target_value_left, target_value_right, q, data_left, data_right, column):
    """
    Convert matplotlib one_column_helper_ratios to Plotly.
    points: 1D array of points
    iterations: 1D array of iterations (for top axis)
    data_left, data_right: 2D arrays for quantile plotting
    q: starting index for quantile plotting
    """

    # --------------------
    # Left subplot
    # --------------------
    # Horizontal target line
    
    fig.add_trace(go.Scatter(
        x=[points[0], points[-1]], 
        y=[target_value_left, target_value_left], 
        mode='lines', line=dict(dash='dash', width=1, color='black'),
        name='Target Left', legendgroup='Left'
    ), row=1, col=column)
    
    # Quantile helper: assume quantile_helper generates multiple traces
    quantile_helper(fig, points[q:], data_left[q:], row=1, col=column)
   
    # --------------------
    # Right subplot
    # --------------------
    
    fig.add_trace(go.Scatter(
        x=[points[0], points[-1]], 
        y=[target_value_right, target_value_right], 
        mode='lines', line=dict(dash='dash', width=1, color='black'),
        xaxis='x2', yaxis='y2',
        name='Target Right', legendgroup='Right'
    ), row=2, col=column)
    quantile_helper(fig, points[q:], data_right[q:], row=2, col=column)
   
    return fig