"""Easter Egg.

This module was added before ``0.3.0`` release as an Easter Egg.
Contains a simple implementation of fractal.

"""
import numpy as np
from plotly import graph_objects as go

from einsteinpy.ijit import jit


@jit
def _julia(A, c, zabs_max, i, j, dims, x_range, y_range, iter_max):
    width, height = dims
    xmin, xmax = x_range
    ymin, ymax = y_range
    xwidth, ywidth = xmax - xmin, ymax - ymin
    it = 0
    z = complex((i / width) * xwidth + xmin + 1j * ((j / height) * ywidth + ymin))
    while abs(z) < zabs_max and it < iter_max:
        z = z**2 + c
        it += 1
    A[i, j] = (it / iter_max) ** 0.2


def _fractal_img(
    dims=(384, 384),
    angle=2.75,
    zabs_max=20,
    iter_max=64,
    x_range=(-1.6, 1.6),
    y_range=(-1.6, 1.6),
):
    width, height = dims
    A = np.zeros((width, height), dtype=float)
    c = 0.80 * np.exp(1j * angle)
    for i in range(width):
        for j in range(height):
            _julia(A, c, zabs_max, i, j, dims, x_range, y_range, iter_max)
    return A


def fractal(start_angle=np.pi / 3, end_angle=np.pi, divs=12, show=True):
    """
    It's an Easter Egg.

    This function plots fractals arising out of a specific class of functions
    from Julia set. The plot also provides a slider to visualize various angles
    which can act as parameters for the complex function.

    Parameters
    ----------
    start_angle : float
        Starting angle for the slider. Defaults to ``pi/3``.
    end_angle : float
        Ending angle for the slider. Defaults to ``pi``.
    divs : int
        Number of divisions between ``start_angle`` and ``end_angle``.
        Defaults to ``12``.
    show : bool
        Shows plot if ``True``. Defaults to ``True``.

    Returns
    -------
    ~plotly.graph_objects.Figure
        Instance of plot created.

    """
    # Generate angles
    angles = np.linspace(start_angle, end_angle, divs)
    
    # Generate fractal images for each angle and create frames
    frames = []
    for angle in angles:
        A = _fractal_img(angle=angle)
        frames.append(go.Frame(data=[go.Heatmap(z=A)], name=str(angle)))
    
    # Create the initial figure with the first fractal image
    A0 = _fractal_img(angle=angles[0])
    fig = go.Figure(data=[go.Heatmap(z=A0)], frames=frames)
    
    # Add slider for navigating between angles
    fig.update_layout(
        sliders=[{
            'active': 0,
            'yanchor': 'top',
            'xanchor': 'left',
            'currentvalue': {
                'font': {'size': 20},
                'prefix': 'Angle: ',
                'visible': True,
                'xanchor': 'right'
            },
            'transition': {'duration': 300, 'easing': 'cubic-in-out'},
            'pad': {'b': 10, 't': 50},
            'len': 0.9,
            'x': 0.1,
            'y': 0,
            'steps': [{
                'args': [[str(angle)], {
                    'frame': {'duration': 300, 'redraw': True},
                    'mode': 'immediate',
                    'transition': {'duration': 300}
                }],
                'label': f'{angle:.4f}',
                'method': 'animate'
            } for angle in angles]
        }]
    )
    
    if show:
        fig.show()
    
    return fig
