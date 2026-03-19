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
        self.is_intensity_plot = is_line_plot

    def plot(self):
        """
        Plots the shadow.
        """
        if self.is_intensity_plot:
            # Line plot - plot the intensity values
            plt.figure(figsize=(7, 7))
            plt.plot(self.shadow.intensity)
            plt.title("Shadow Intensity")
            plt.xlabel("Position")
            plt.ylabel("Intensity")
        else:
            # Contour plot - set up values for pcolormesh in show()
            self.values1 = self.shadow.values
            self.r1 = self.shadow.r
            self.theta1 = self.shadow.theta

    def show(self):
        """
        Shows the plot.
        """
        if self.is_intensity_plot:
            plt.show()
        else:
            xx = self.r1 * np.cos(self.theta1)
            yy = self.r1 * np.sin(self.theta1)
            plt.figure(figsize=(7, 7))
            plt.pcolormesh(xx, yy, self.values1, cmap=plt.cm.afmhot, shading="gouraud")
            plt.title("Schwarzschild Black Hole")
            plt.gca().set_aspect("equal", adjustable="box")
