import numpy as np
from astropy import units as u

from einsteinpy import constant
from einsteinpy.metric import BaseMetric
from einsteinpy.utils import CoordinateError

_c = constant.c.value


class Kerr(BaseMetric):
    """
    Class for defining the Kerr Geometry

    """

    @u.quantity_input(M=u.kg, a=u.one)
    def __init__(self, coords, M, a):
        """
        Constructor

        Parameters
        ----------
        coords : ~einsteinpy.coordinates.differential.*
            Coordinate system, in which Metric is to be represented
        M : ~astropy.units.quantity.Quantity
            Mass of gravitating body, e.g. Black Hole
        a : ~astropy.units.quantity.Quantity
            Spin Parameter

        """
        self.M = M.to(u.kg)
        self.a = a.decompose()
        self.coords = coords
        self.name = "Kerr"

    def metric_covariant(self, x_vec):
        """
        Returns Covariant Kerr Metric Tensor         in chosen Coordinates

        Parameters
        ----------
        x_vec : array_like
            Position 4-Vector

        Returns
        -------
        ~numpy.ndarray
            Covariant Kerr Metric Tensor in chosen Coordinates
            Numpy array of shape (4,4)

        Raises
        ------
        CoordinateError
            Raised, if the metric is not available in             the supplied Coordinate System

        """
        coords = self.coords
        if coords.name == "BoyerLindquist":
            return self._g_cov_bl(x_vec)
        else:
            raise CoordinateError(
                "Kerr Metric not available in {}".format(coords.name)
            )

    def _g_cov_bl(self, x_vec):
        """
        Returns Covariant Kerr Metric Tensor         in Boyer-Lindquist coordinates

        Parameters
        ----------
        x_vec : array_like
            Position 4-Vector

        Returns
        -------
        ~numpy.ndarray
            Covariant Kerr Metric Tensor             in Boyer-Lindquist coordinates
            Numpy array of shape (4,4)

        """
        x_vec = np.array(x_vec)
        t, r, theta, phi = x_vec[0], x_vec[1], x_vec[2], x_vec[3]

        M = self.M.value
        a = self.a.value

        rs = 2 * M * constant.G.value / (_c ** 2)
        rho_sq = r ** 2 + (a * np.cos(theta)) ** 2
        delta = r ** 2 - rs * r + a ** 2

        g = np.zeros((4, 4), dtype=np.float64)

        # g_tt
        g[0, 0] = -(1 - rs * r / rho_sq)

        # g_tphi
        g[0, 3] = g[3, 0] = -rs * r * a * np.sin(theta) ** 2 / rho_sq

        # g_rr
        g[1, 1] = rho_sq / delta

        # g_theta_theta
        g[2, 2] = rho_sq

        # g_phi_phi
        g[3, 3] = np.sin(theta) ** 2 * (
            r ** 2 + a ** 2 + rs * r * a ** 2 * np.sin(theta) ** 2 / rho_sq
        )

        return g

    def _dg_dx_bl(self, x_vec):
        """
        Returns derivative of each Kerr Metric component         w.r.t. coordinates in Boyer-Lindquist Coordinate System

        Parameters
        ----------
        x_vec : array_like
            Position 4-Vector

        Returns
        -------
        dgdx : ~numpy.ndarray
            Array, containing derivative of each Kerr Metric             component w.r.t. coordinates             in Boyer-Lindquist Coordinate System
            Numpy array of shape (4,4,4)
            dgdx[0], dgdx[1], dgdx[2] & dgdx[3] contain             derivatives of metric w.r.t. t, r, theta & phi respectively

        """
        x_vec = np.array(x_vec)
        t, r, theta, phi = x_vec[0], x_vec[1], x_vec[2], x_vec[3]

        M = self.M.value
        a = self.a.value

        rs = 2 * M * constant.G.value / (_c ** 2)
        rho_sq = r ** 2 + (a * np.cos(theta)) ** 2
        delta = r ** 2 - rs * r + a ** 2

        dgdx = np.zeros((4, 4, 4), dtype=np.float64)

        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)

        # Derivatives with respect to t (index 0) are all zero
        # (metric components don't depend on t)

        # Derivatives with respect to r (index 1)
        drho_sq_dr = 2 * r
        ddelta_dr = 2 * r - rs

        # dg_tt/dr
        dgdx[1, 0, 0] = rs * (r / rho_sq - 1.0 / drho_sq_dr * r ** 2 / rho_sq ** 2 * drho_sq_dr)
        dgdx[1, 0, 0] = rs * (1.0 / rho_sq - r * drho_sq_dr / rho_sq ** 2)

        # dg_tphi/dr
        dgdx[1, 0, 3] = -rs * a * sin_theta ** 2 * (1.0 / rho_sq - r * drho_sq_dr / rho_sq ** 2)

        # dg_rr/dr
        dgdx[1, 1, 1] = (drho_sq_dr * delta - rho_sq * ddelta_dr) / delta ** 2

        # dg_thetatheta/dr
        dgdx[1, 2, 2] = drho_sq_dr

        # dg_phiphi/dr
        dgdx[1, 3, 3] = sin_theta ** 2 * (
            2 * r + rs * a ** 2 * sin_theta ** 2 * (1.0 / rho_sq - r * drho_sq_dr / rho_sq ** 2)
        )

        # Derivatives with respect to theta (index 2)
        drho_sq_dtheta = 2 * a ** 2 * cos_theta * (-sin_theta)
        ddelta_dtheta = 0  # delta doesn't depend on theta

        # dg_tt/dtheta
        dgdx[2, 0, 0] = rs * r * drho_sq_dtheta / rho_sq ** 2

        # dg_tphi/dtheta
        dgdx[2, 0, 3] = -rs * r * a * (2 * sin_theta * cos_theta * 1.0 / rho_sq - sin_theta ** 2 * drho_sq_dtheta / rho_sq ** 2)

        # dg_rr/dtheta
        dgdx[2, 1, 1] = (drho_sq_dtheta * delta - rho_sq * ddelta_dtheta) / delta ** 2

        # dg_thetatheta/dtheta
        dgdx[2, 2, 2] = drho_sq_dtheta

        # dg_phiphi/dtheta
        dgdx[2, 3, 3] = (2 * sin_theta * cos_theta) * (
            r ** 2 + a ** 2 + rs * r * a ** 2 * sin_theta ** 2 / rho_sq
        ) + sin_theta ** 2 * (
            rs * r * a ** 2 * (2 * sin_theta * cos_theta * 1.0 / rho_sq - sin_theta ** 2 * drho_sq_dtheta / rho_sq ** 2)
        )

        # Derivatives with respect to phi (index 3) are all zero
        # (metric components don't depend on phi)

        return dgdx

    def _christoffels(self, x_vec):
        """
        Returns Christoffel Symbols for Kerr Metric in chosen Coordinates

        Parameters
        ----------
        x_vec : array_like
            Position 4-Vector

        Returns
        -------
        ~numpy.ndarray
            Christoffel Symbols for Kerr Metric             in chosen Coordinates
            Numpy array of shape (4,4,4)

        Raises
        ------
        CoordinateError
            Raised, if the Christoffel symbols are not             available in the supplied Coordinate System

        """
        coords = self.coords
        if coords.name == "BoyerLindquist":
            return self._ch_sym_bl(x_vec)
        else:
            raise CoordinateError(
                "Christoffel Symbols for Kerr Metric not available in {}".format(
                    coords.name
                )
            )

    def _ch_sym_bl(self, x_vec):
        """
        Returns Christoffel Symbols for Kerr Metric         in Boyer-Lindquist Coordinates

        Parameters
        ----------
        x_vec : array_like
            Position 4-Vector

        Returns
        -------
        ~numpy.ndarray
            Christoffel Symbols for Kerr Metric             in Boyer-Lindquist Coordinates
            Numpy array of shape (4,4,4)

        """
        g = self._g_cov_bl(x_vec)
        dgdx = self._dg_dx_bl(x_vec)

        christoffels = np.zeros((4, 4, 4), dtype=np.float64)

        for i in range(4):
            for j in range(4):
                for k in range(4):
                    christoffels[i, j, k] = 0.5 * sum(
                        g[i, l] * (dgdx[j, l, k] + dgdx[k, l, j] - dgdx[j, k, l])
                        for l in range(4)
                    )

        return christoffels

    def _f_vec(self, lambda_, vec):
        """
        Returns f_vec for Kerr Metric in chosen coordinates
        To be used for solving Geodesics ODE

        Parameters
        ----------
        lambda_ : float
            Parameterizes current integration step
            Used by ODE Solver

        vec : array_like
            Length-8 Vector, containing 4-Position & 4-Velocity

        Returns
        -------
        ~numpy.ndarray
            f_vec for Kerr Metric in chosen coordinates
            Numpy array of shape (8)

        Raises
        ------
        CoordinateError
            Raised, if ``f_vec`` is not available in             the supplied Coordinate System

        """
        coords = self.coords
        if coords.name == "BoyerLindquist":
            return self._f_vec_bl(lambda_, vec)
        else:
            raise CoordinateError(
                "f_vec for Kerr Metric not available in {}".format(coords.name)
            )

    def _f_vec_bl(self, lambda_, vec):
        """
        Returns f_vec for Kerr Metric         in Boyer-Lindquist Coordinates
        To be used for solving Geodesics ODE

        Parameters
        ----------
        lambda_ : float
            Parameterizes current integration step
            Used by ODE Solver

        vec : array_like
            Length-8 Vector, containing 4-Position & 4-Velocity

        Returns
        -------
        ~numpy.ndarray
            f_vec for Kerr Metric in Boyer-Lindquist Coordinates
            Numpy array of shape (8)

        """
        x_vec = vec[:4]
        u_vec = vec[4:]

        christoffels = self._ch_sym_bl(x_vec)

        f_vec = np.zeros(8, dtype=np.float64)

        # Position derivatives: dx^i/dlambda = u^i
        f_vec[:4] = u_vec

        # Velocity derivatives: du^i/dlambda = -Gamma^i_jk * u^j * u^k
        for i in range(4):
            f_vec[4 + i] = -sum(
                christoffels[i, j, k] * u_vec[j] * u_vec[k] for j in range(4) for k in range(4)
            )

        return f_vec

    @staticmethod
    def nonzero_christoffels():
        """
        Returns a list of tuples consisting of indices         of non-zero Christoffel Symbols in Kerr Metric,         computed in real-time

        Returns
        -------
        list
            List of tuples
            Each tuple (i,j,k) represents Christoffel Symbols,             with i as upper index and j, k as lower indices.

        """
        nonzero = [
            (0, 0, 1), (0, 0, 2), (0, 1, 0), (0, 1, 3), (0, 2, 0), (0, 2, 3),
            (0, 3, 1), (0, 3, 2), (1, 0, 0), (1, 0, 3), (1, 1, 1), (1, 1, 2),
            (1, 2, 1), (1, 2, 2), (1, 3, 3), (2, 0, 0), (2, 0, 3), (2, 1, 1),
            (2, 1, 2), (2, 2, 1), (2, 3, 3), (3, 0, 1), (3, 0, 2), (3, 1, 0),
            (3, 1, 3), (3, 2, 0), (3, 2, 3), (3, 3, 1), (3, 3, 2)
        ]
        return nonzero
