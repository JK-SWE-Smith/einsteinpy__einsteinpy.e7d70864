"""Docstring for base_metric.py module

This module defines the ``BaseMetric`` class, which is the base class for all \
metrics in EinsteinPy. This class contains several utilities, that are \
used in ``einsteinpy.metric`` to define classes for vacuum solutions. Users are \
advised to inherit this class, while defining their own metric classes. \
Two parameters to note are briefly described below:

- ``metric_cov``: User-supplied function, defining the covariant form of the metric tensor. Users need \
    to supply just this to completely determine the metric tensor, as the contravariant form \
    is calculated and accessed through a predefined method, ``metric_contravariant()``.
- ``perturbation``: User-supplied function, defining a perturbation to the metric. Currently, no checks are \
    performed to ascertain the physicality of the resulting perturbed metric. Read the documentation \
    on ``metric_covariant()`` below, to learn more.

Also, note that, users should call ``metric_covariant`` to access the perturbed, covariant form of the metric. \
For unperturbed underlying metric, users should call ``metric_cov``, which returns the metric, that they had \
supplied.

"""
import warnings

import numpy as np
from astropy import units as u

from einsteinpy import constant
from einsteinpy.units import primitive
from einsteinpy.utils import CoordinateError

_c = constant.c.value
_G = constant.G.value
_Cc = constant.coulombs_const.value


class BaseMetric:
    """
    For defining a general Metric

    """

    @u.quantity_input(M=u.kg, a=u.one, Q=u.C)
    def __init__(
        self,
        coords,
        M,
        a=0 * u.one,
        Q=0 * u.C,
        name="Base Metric",
        metric_cov=None,
        christoffels=None,
        f_vec=None,
        perturbation=None,
    ):
        """
        Constructor

        Parameters
        ----------
        coords : ~einsteinpy.coordinates.differential.*
            Coordinate system, in which Metric is to be represented
        M : ~astropy.units.quantity.Quantity
            Mass of gravitating body, e.g. Black Hole
        a : ~astropy.units.quantity.Quantity
            Dimensionless Spin Parameter
            Defaults to ``0``
        Q : ~astropy.units.quantity.Quantity
            Charge on gravitating body, e.g. Black Hole
            Defaults to ``0 C``
        name : str, optional
            Name of the Metric Tensor. Defaults to ``"Base Metric"``
        metric_cov : callable, optional
            Function, defining Covariant Metric Tensor
            It should return a real-valued tensor (2D Array), at supplied coordinates
            Defaults to ``None``
            Consult pre-defined classes for function definition
        christoffels : callable, optional
            Function, defining Christoffel Symbols
            It should return a real-valued (4,4,4) array, at supplied coordinates
            Defaults to ``None``
            Consult pre-defined classes for function definition
        f_vec : callable, optional
            Function, defining RHS of Geodesic Equation
            It should return a real-valued (8) vector, at supplied coordinates
            Defaults to ``None``
            Consult pre-defined classes for function definition
        perturbation : callable, optional
            Function, defining Covariant Perturbation Tensor
            It should return a real-valued tensor (2D Array), at supplied coordinates
            Defaults to ``None``
            Function definition similar to ``metric_cov``

        """
        self.name = name
        self.coords = coords
        self.M = M
        self.a = a
        self.Q = Q
        self.metric_cov = metric_cov
        self.christoffels = christoffels
        self.f_vec = f_vec
        self.perturbation = perturbation
        # Need physical checks for `perturbation`
        # Expert opinion needed - Gauge Fixing

        self.sch_rad = self.schwarzschild_radius(M)

    def __str__(self):
        return f"(\n\
            Name: ({self.name}),\n\
            Coordinates: ({self.coords}),\n\
            Mass: ({self.M}),\n\
            Spin parameter: ({self.a}),\n\
            Charge: ({self.Q}),\n\
            Schwarzschild Radius: ({self.sch_rad})\n)"

    def __repr__(self):
        return f"(\n\
            Name: ({self.name}),\n\
            Coordinates: ({self.coords}),\n\
            Mass: ({self.M}),\n\
            Spin parameter: ({self.a}),\n\
            Charge: ({self.Q}),\n\
            Schwarzschild Radius: ({self.sch_rad})\n)"

    @staticmethod
    def sigma(r, theta, M, a):
        """
        Returns the value of ``r**2 + alpha**2 * cos(theta)**2``
        Specific to Boyer-Lindquist coordinates
        Applies to Kerr Geometry

        Parameters
        ----------
        r : float or ~astropy.units.quantity.Quantity
            r-component of 4-Position
        theta : float or ~astropy.units.quantity.Quantity
            theta-component of 4-Position
        M : float or ~astropy.units.quantity.Quantity
            Mass of gravitating body
        a : float or ~astropy.units.quantity.Quantity
            Spin Parameter

        Returns
        -------
        float
            The value of ``r**2 + alpha**2 * cos(theta)**2``

        """
        r, theta, M, a = primitive(r, theta, M, a)
        alpha = BaseMetric.alpha(M, a)
        sigma = (r**2) + ((alpha * np.cos(theta)) ** 2)
        return sigma

    @staticmethod
    def delta(r, M, a, Q=0):
        """
        Returns the value of ``r**2 - r_s * r + alpha**2 + r_Q**2``
        Specific to Boyer-Lindquist coordinates
        Applies to Kerr & Kerr-Newman Geometries

        Parameters
        ----------
        r : float or ~astropy.units.quantity.Quantity
            r-component of 4-Position
        M : float or ~astropy.units.quantity.Quantity
            Mass of gravitating body
        a : float or ~astropy.units.quantity.Quantity
            Spin Parameter
        Q : float or ~astropy.units.quantity.Quantity, optional
            Charge on gravitating body
            Defaults to ``0`` (for Kerr Geometry)

        Returns
        -------
        float
            The value of ``r**2 - r_s * r + alpha**2 + r_Q**2``

        """
        r, M, a, Q = primitive(r, M, a, Q)
        r_s = 2 * M * _G / _c**2
        alpha = BaseMetric.alpha(M, a)
        # Square of Geometrized Charge
        r_Q2 = (Q**2) * _G * _Cc / _c**4
        delta = (r**2) - (r_s * r) + (alpha**2) + r_Q2

        return delta

    @staticmethod
    def rho(r, theta, M, a):
        """
        Returns the value of ``sqrt(r**2 + alpha**2 * cos(theta)**2) == sqrt(sigma)``
        Specific to Boyer-Lindquist coordinates
        Applies to Kerr-Newman Geometry

        Parameters
        ----------
        r : float or ~astropy.units.quantity.Quantity
            r-component of 4-Position
        theta : float or ~astropy.units.quantity.Quantity
            theta-component of 4-Position
        M : float or ~astropy.units.quantity.Quantity
            Mass of gravitating body
        a : float or ~astropy.units.quantity.Quantity
            Spin Parameter

        Returns
        -------
        float
            The value of ``sqrt(r**2 + alpha**2 * cos(theta)**2) == sqrt(sigma)``

        """
        return np.sqrt(BaseMetric.sigma(r, theta, M, a))

    @staticmethod
    def schwarzschild_radius(M):
        """
        Returns Schwarzschild Radius

        Parameters
        ----------
        M : float or ~astropy.units.quantity.Quantity
            Mass of gravitating body

        Returns
        -------
        float
            Schwarzschild Radius for a given mass
        """
        (M,) = primitive(M)

        return 2 * _G * M / _c**2

    @staticmethod
    def alpha(M, a):
        """
        Returns Rotational Length Parameter (alpha) that is used \
        in the Metric. Following equations are relevant:
        alpha = J / Mc
        a = Jc / GM**2
        alpha = GMa / c**2
        where, 'a' is the dimensionless Spin Parameter (0 <= a <= 1)

        Parameters
        ----------
        M : float or ~astropy.units.quantity.Quantity
            Mass of gravitating body
        a : float or ~astropy.units.quantity.Quantity
            Number between 0 and 1

        Returns
        -------
        float
            Rotational Length Parameter

        Raises
        ------
        ValueError
            If a is not between 0 and 1

        """
        M, a = primitive(M, a)
        if a < 0 or a > 1:
            raise ValueError("Spin Parameter, a, should be between 0 and 1.")
        half_rs = _G * M / _c**2

        return a * half_rs

    def singularities(self):
        """
        Returns the Singularities of the Metric
        Depends on the choice of Coordinate Systems
        Applies to Kerr and Kerr-Newman Geometries

        Returns
        -------
        dict
            Dictionary of singularities in the geometry
            ``{
            "inner_ergosphere": function(theta),
            "inner_horizon": float,
            "outer_horizon": float,
            "outer_ergosphere": function(theta)
            }``

        Raises
        ------
        CoordinateError
            If ``einsteinpy.metric.*`` does not have the metric in the         coordinate system, the metric object has been instantiated with

        """
        M = self.M
        a = self.a
        Q = self.Q
    
        # Get primitive values (strip units)
        M, a, Q = primitive(M, a, Q)
    
        # Calculate Schwarzschild radius
        r_s = 2 * _G * M / _c**2
    
        # Calculate alpha (rotational length parameter)
        alpha = a * r_s / 2
    
        # Calculate geometrized charge squared
        r_Q2 = (Q**2) * _G * _Cc / _c**4
    
        # Calculate discriminant for horizons: r_s^2 - 4*(alpha^2 + r_Q^2)
        discriminant = r_s**2 - 4 * (alpha**2 + r_Q2)
    
        if discriminant < 0:
            # Naked singularity case
            raise CoordinateError(
                "Naked Singularity encountered! "
                "Coordinate system not suitable for this metric."
            )
    
        sqrt_disc = np.sqrt(discriminant)
    
        # Calculate horizons
        outer_horizon = (r_s + sqrt_disc) / 2
        inner_horizon = (r_s - sqrt_disc) / 2
    
        # Define ergosphere functions
        def outer_ergosphere(theta):
            """
            Returns the value of outer ergosphere at given theta
            """
            theta = primitive(theta)
            # r_e+ = r_s + sqrt(r_s^2 - 4*(alpha^2*cos^2(theta) + r_Q^2))
            disc_ergo = r_s**2 - 4 * ((alpha * np.cos(theta))**2 + r_Q2)
            if disc_ergo < 0:
                raise CoordinateError(
                    "Outer ergosphere undefined for this theta value!"
                )
            return r_s + np.sqrt(disc_ergo)
    
        def inner_ergosphere(theta):
            """
            Returns the value of inner ergosphere at given theta
            """
            theta = primitive(theta)
            # r_e- = r_s - sqrt(r_s^2 - 4*(alpha^2*cos^2(theta) + r_Q^2))
            disc_ergo = r_s**2 - 4 * ((alpha * np.cos(theta))**2 + r_Q2)
            if disc_ergo < 0:
                raise CoordinateError(
                    "Inner ergosphere undefined for this theta value!"
                )
            return r_s - np.sqrt(disc_ergo)
    
        return {
            "inner_ergosphere": inner_ergosphere,
            "inner_horizon": inner_horizon,
            "outer_horizon": outer_horizon,
            "outer_ergosphere": outer_ergosphere
        }

    def metric_covariant(self, x_vec):
        """
        Returns Covariant Metric Tensor
        Adds Kerr-Schild (Linear) Perturbation to metric, \
        if ``perturbation`` is defined in Metric object
        Currently, this does not consider Gauge Fixing or \
        any physical checks for the ``perturbation`` matrix. \
        Please exercise caution while using ``perturbation``.

        Parameters
        ----------
        x_vec : array_like
            Position 4-Vector

        Returns
        -------
        ~numpy.ndarray
            Covariant Metric Tensor
            Numpy array of shape (4,4)

        """
        g_cov = self.metric_cov(x_vec)

        if self.perturbation:
            p_cov = self.perturbation(x_vec)
            return g_cov + p_cov

        return g_cov

    def metric_contravariant(self, x_vec):
        """
        Returns Contravariant Metric Tensor
        Adds Kerr-Schild (Linear) Perturbation to metric, \
        if ``perturbation`` is not None in Metric object
        Currently, this does not consider Gauge Fixing or \
        any physical checks for the ``perturbation`` matrix. \
        Please exercise caution while using ``perturbation``.

        Parameters
        ----------
        x_vec : array_like
            Position 4-Vector

        Returns
        -------
        ~numpy.ndarray
            Contravariant Metric Tensor

        """
        g_cov = self.metric_covariant(x_vec)
        g_contra = np.linalg.inv(g_cov)

        return g_contra

    # Deprecated function
    def calculate_trajectory(
        self,
        start_lambda=0.0,
        end_lambda=10.0,
        stop_on_singularity=True,
        OdeMethodKwargs={"stepsize": 1e-3},
        return_cartesian=False,
    ):
        """
        Deprecated in 0.4.0.
        Please use ``einsteinpy.Geodesic``.

        Calculate trajectory in manifold according to geodesic equation

        """
        warnings.warn(
            "calculate_trajectory() \
            has been deprecated in Version 0.4.0 \
            Please use einsteinpy.Geodesic.calculate_trajectory()!",
            DeprecationWarning,
        )
