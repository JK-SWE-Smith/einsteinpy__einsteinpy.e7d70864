import numpy as np
from matplotlib import pyplot as plt


class ShadowPlotter:
    """
    Class for plotting and visualising shadows
    """

    def __init__(self, shadow, is_line_plot=True):
        """
        Constructor for plotter.

        Parameters
        ----------
        shadow : ~einsteinpy.rays.Shadow
            The shadow object
        is_line_plot : bool, optional
            If the plot is a line plot or a contour plot. Defaults to True.
        """
        self.shadow = shadow
        self.is_line_plot = is_line_plot
        self.figure = None
        self.axes = None

    def plot(self):
        """
        Plots the shadow.
        """
        self.figure, self.axes = plt.subplots(figsize=(8, 8))
        
        if self.is_line_plot:
            # Line plot - plot the shadow data as a line
            self.axes.plot(self.shadow.array)
        else:
            # Contour plot - plot the shadow data as contours
            self.axes.contour(self.shadow.array)
        
        self.axes.set_title('Shadow Plot')
        self.axes.set_xlabel('x')
        self.axes.set_ylabel('y')
        
    def show(self):
        """
        Shows the plot.
        """
        if self.figure is not None:
            plt.show()
