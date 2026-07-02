import os
import numpy as np
from dash import Dash, html, dcc, Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from core.bayesian_mixture_model import Model
from .plotter_helpers import one_column_helper_ratios_plotly
from pathlib import Path
import os

REPO_ROOT = Path(__file__).resolve().parents[1]

app = Dash(__name__)

# ------------------------
# App layout
# ------------------------
app.layout = html.Div([
    html.H3("Adaptive Bosonic State Reconstruction", 
        style={
            "textAlign": "center",
            "fontSize": "36px",
            "marginBottom": "20px",
            "fontWeight": "bold",
            "marginBottom": "30px"  
    }),

    html.Div([
        dcc.Input(id="folder-input", type="text",
                  placeholder="Type folder path...", style={'width': '80%'}),
        # Dropdown overlayed
        dcc.Dropdown(id="folder-suggestions",
                     options=[],
                     placeholder="Suggestions",
                     style={'width': '80%'}),

    html.Button("Load", id="load-button"),

    html.Div(
        dcc.Graph(id="main-figure"),
        id="graph-container"
    )
    ],
    style={
        "display": "flex",
        "flexDirection": "column",
        "alignItems": "center", 
        "gap": "10px"
    }),
])

# ------------------------
# Update suggestions based on typed path
# ------------------------
@app.callback(
    Output("folder-suggestions", "options"),
    Input("folder-input", "value")
)

def update_suggestions(typed_path):
    # Empty input: offer useful starting locations
    if not typed_path:
        return [
            {"label": "Example data", "value": str(REPO_ROOT / "example_data")},
            {"label": "Home", "value": str(Path.home())},
        ]

    if not os.path.exists(typed_path):
        return []

    try:
        subfolders = [
            os.path.join(typed_path, d) + os.sep
            for d in os.listdir(typed_path)
            if os.path.isdir(os.path.join(typed_path, d))
        ]
        subfolders.sort()
        return [{"label": s, "value": s} for s in subfolders[:50]]
    except PermissionError:
        return []

# ------------------------
# When user selects suggestion, update input value
# ------------------------
@app.callback(
    Output("folder-input", "value"),
    Input("folder-suggestions", "value"),
    State("folder-input", "value")
)
def select_suggestion(suggestion, typed_value):
    if suggestion:
        return suggestion
    return typed_value

# ------------------------
# Plot selected folder
# ------------------------

@app.callback(
    Output("main-figure", "figure"),
    Output("graph-container", "style"),
    Input("load-button", "n_clicks"),
    State("folder-input", "value"),
)
def update_plot(n_clicks, folder_path):
    if not folder_path or not os.path.exists(folder_path):
        return{}, {"display": "none"}
    
    #data = load_dataset(folder_path)
    with open(folder_path + '/run0.json') as f:
        data = json.load(f)
    with open(folder_path + '/fidelities_and_residuals.json') as f:
        statistics_data = json.load(f)
    sigma_left, sigma_right = np.array(statistics_data['sigma_left']), np.array(statistics_data['sigma_right'])
    f_to_fit, res_fit = np.array(statistics_data['f_to_fit']), np.array(statistics_data['res_fit'])
    iterations = np.arange(np.shape(sigma_left)[1])
    bs = 10
    points = (iterations)*bs
    if data is None:
        return {}, {"display": "none"}

    fig = make_subplots(
        rows=2, cols=3,
        column_widths=[0.28, 0.22, 0.22], 
        horizontal_spacing=0.1,
        specs=[
            [{"type":"heatmap"}, {"type":"xy"}, {"type":"xy"},],
            [{"type":"heatmap"}, {"type":"xy"}, {"type":"xy"}]
        ],
        #shared_xaxes='columns',  # share x-axis for second row
        #horizontal_spacing=0.05,
        #vertical_spacing=0.1,
        subplot_titles=["Reconstructed Wigner Map", '', '', "Measured Points", '', '']
    )

    # Reconstructed Wigner
    wmodel = Model.get_from_parameters(data['reconstruction_params'][-1])
    xlim = np.max([np.abs(wmodel.gauss_left.mean[0]), np.abs(wmodel.gauss_right.mean[0])])
    ylim = np.max([np.abs(wmodel.gauss_left.mean[1]), np.abs(wmodel.gauss_right.mean[1])])
    xrange = 2*xlim
    yrange = ylim + 1.75
    x = np.linspace(-xrange, xrange, 501)
    y = np.linspace(-yrange, yrange, 501)
    wigner = wmodel.get_density(*np.meshgrid(x, y))
    fig.add_trace(go.Heatmap(z=wigner, x=x, y=y, 
                             #colorscale = [[0, 'blue'], [0.5, 'white'], [1, 'red']], 
                             coloraxis="coloraxis1", 
                             zmid=0, zmin = -2/np.pi, zmax = 2/np.pi), row=1, col=1)
    #/mnt/bigshare/Measurements/Vasilisa/2025-03-18_OptimalControl/Reconstructor3/Cat2/entropy_1p5_to_-2_reg_0p2_40_init_100_avg/batch_10/

    # Measured points
    fig.add_trace(go.Scatter(x=data['X'], y=data['Y'], 
                            mode='markers',
                            marker=dict(
                                color=data['P'],              # values to map to color
                                #colorscale = [[0, 'blue'], [0.5, 'white'], [1, 'red']],           # colormap
                                coloraxis="coloraxis1", 
                                size=6,
                                showscale=False,
                                cmin = -2/np.pi, cmax = 2/np.pi,
                                line=dict(width=2, color='DarkSlateGrey')
                            )), row=2, col=1)

    one_column_helper_ratios_plotly(fig, points, iterations, None, None, 1, 
                                    data_left = np.mean(sigma_left[:, :, :, 0]/sigma_left[:, :, :, 1], axis = 2), 
                                    data_right = np.mean(sigma_right[:, :, :, 0]/sigma_right[:, :, :, 1], axis = 2),
                                    column = 2)
    
    one_column_helper_ratios_plotly(fig, points, iterations, None, None, 1, 
                                    data_left = 1 - np.mean(f_to_fit, axis = 2), 
                                    data_right = np.mean(res_fit, axis = 2),
                                    column = 3)

    fig.update_layout(height=600, width=1200, showlegend=False,
                        coloraxis1=dict(
                            colorscale = [[0, 'blue'], [0.5, 'white'], [1, 'red']],     
                            cmin=-2/np.pi,
                            cmax=2/np.pi,
                            colorbar=dict(
                                orientation = 'h',
                                x=0.15,   # position next to first column
                                y = -0.2,
                                len=0.3   # height
                            )))

    fig.update_layout(
        plot_bgcolor='white',
        yaxis_scaleanchor="x",      
        yaxis4_scaleanchor="x4"    
    )
    fig.update_xaxes(
        mirror=True,
        ticks='outside',
        showline=True,
        zerolinecolor = 'lightgrey',
        linecolor='black',
        gridcolor='lightgrey',
        range = [-xrange, xrange],
        row = 1, col = 1
    )
    fig.update_xaxes(
        mirror=True,
        ticks='outside',
        showline=True,
        zerolinecolor = 'lightgrey',
        linecolor='black',
        gridcolor='lightgrey',
        range = [-xrange, xrange],
        row = 2, col = 1
    )
    fig.update_yaxes(
        mirror=True,
        ticks='outside',
        showline=True,
        linecolor='black',
        range = [-yrange, yrange],
        row = 1, col = 1
    )
    fig.update_yaxes(
        mirror=True,
        ticks='outside',
        zerolinecolor = 'lightgrey',
        showline=True,
        linecolor='black',
        gridcolor='lightgrey',
        range = [-yrange, yrange],
        row = 2, col = 1
    )
    for i in range(1, 3):
        for j in range(2, 4):
            fig.update_xaxes(
                mirror=True,
                ticks='outside',
                showline=True,
                zerolinecolor = 'lightgrey',
                linecolor='black',
                gridcolor='lightgrey',
                row = i, col = j
            )
            fig.update_yaxes(
                mirror=True,
                ticks='outside',
                zerolinecolor = 'lightgrey',
                showline=True,
                linecolor='black',
                gridcolor='lightgrey',
                row = i, col = j
            )

    fig.update_xaxes(title_text="Number of measured points", row=1, col=2)
    fig.update_xaxes(title_text="Number of measured points", row=1, col=3)
    fig.update_xaxes(title_text="Number of measured points", row=2, col=2)
    fig.update_xaxes(title_text="Number of measured points", row=2, col=3)
    fig.update_yaxes(title_text="Left σ ratio", row=1, col=2)
    fig.update_yaxes(title_text="Right σ ratio", row=2, col=2)
    fig.update_yaxes(title_text="1 - F", row=1, col=3)
    fig.update_yaxes(title_text="Residuals", row=2, col=3)
    fig.update_layout(autosize = True)
    return fig, {"display": "block"}

if __name__ == "__main__":
    app.run(debug=True, port=8062)