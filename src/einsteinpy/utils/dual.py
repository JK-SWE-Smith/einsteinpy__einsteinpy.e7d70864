import numpy as np


class DualNumber:
    """
    Numbers of the form, :math:`a + b\\epsilon`, where
    :math:`\\epsilon^2 = 0` and :math:`\\epsilon \\ne 0`.
    Their addition and multiplication properties make them
    suitable for Automatic Differentiation (AD).
    EinsteinPy uses AD for solving Geodesics in arbitrary spacetimes.
    This module is based on [1]_.

    References
    ----------
    .. [1] Christian, Pierre and Chan, Chi-Kwan;
        "FANTASY: User-Friendly Symplectic Geodesic Integrator
        for Arbitrary Metrics with Automatic Differentiation";
        `2021 ApJ 909 67 <https://doi.org/10.3847/1538-4357/abdc28>`__

    """

    def __init__(self, val, deriv):
        """
        Constructor

        Parameters
        ----------
        val : float
            Value
        deriv : float
            Directional Derivative

        """
        self.val = val
        self.deriv = deriv

    def __str__(self):
        """TODO: Implement this function"""
        return f"{self.val} + {self.deriv}ε"

    def __repr__(self):
        """TODO: Implement this function"""
        return f"DualNumber({self.val}, {self.deriv})"

    def __add__(self, other):
        """TODO: Implement this function"""
        if isinstance(other, DualNumber):
            return DualNumber(self.val + other.val, self.deriv + other.deriv)
        else:
            return DualNumber(self.val + other, self.deriv)
    __radd__ = __add__

    def __sub__(self, other):
        """TODO: Implement this function"""
        if isinstance(other, DualNumber):
            return DualNumber(self.val - other.val, self.deriv - other.deriv)
        else:
            return DualNumber(self.val - other, self.deriv)

    def __rsub__(self, other):
        """TODO: Implement this function"""
        if isinstance(other, DualNumber):
            return DualNumber(other.val - self.val, other.deriv - self.deriv)
        else:
            return DualNumber(other - self.val, -self.deriv)

    def __mul__(self, other):
        """TODO: Implement this function"""
        if isinstance(other, DualNumber):
            # (a + bε)(c + dε) = ac + (ad + bc)ε
            return DualNumber(
                self.val * other.val,
                self.val * other.deriv + self.deriv * other.val
            )
        else:
            return DualNumber(self.val * other, self.deriv * other)
    __rmul__ = __mul__

    def __truediv__(self, other):
        """TODO: Implement this function"""
        if isinstance(other, DualNumber):
            # (a + bε)/(c + dε) = a/c + (bc - ad)/c² * ε
            return DualNumber(
                self.val / other.val,
                (self.deriv * other.val - self.val * other.deriv) / (other.val ** 2)
            )
        else:
            return DualNumber(self.val / other, self.deriv / other)

    def __rtruediv__(self, other):
        """TODO: Implement this function"""
        # other / self = other / (a + bε)
        # = other/a - other*b/a² * ε
        if isinstance(other, DualNumber):
            return other.__truediv__(self)
        else:
            return DualNumber(other / self.val, -other * self.deriv / (self.val ** 2))

    def __eq__(self, other):
        """TODO: Implement this function"""
        if isinstance(other, DualNumber):
            return self.val == other.val and self.deriv == other.deriv
        else:
            return self.val == other and self.deriv == 0

    def __ne__(self, other):
        """TODO: Implement this function"""
        return not self.__eq__(other)

    def __neg__(self):
        """TODO: Implement this function"""
        return DualNumber(-self.val, -self.deriv)

    def __pow__(self, power):
        """TODO: Implement this function"""
        # (a + bε)^n = a^n + n*a^(n-1)*b*ε
        return DualNumber(
            self.val ** power,
            power * (self.val ** (power - 1)) * self.deriv
        )

    def sin(self):
        """TODO: Implement this function"""
        # sin(a + bε) = sin(a) + cos(a)*b*ε
        import math
        return DualNumber(
            math.sin(self.val),
            math.cos(self.val) * self.deriv
        )

    def cos(self):
        """TODO: Implement this function"""
        # cos(a + bε) = cos(a) - sin(a)*b*ε
        import math
        return DualNumber(
            math.cos(self.val),
            -math.sin(self.val) * self.deriv
        )

    def tan(self):
        """TODO: Implement this function"""
        # tan(a + bε) = tan(a) + sec²(a)*b*ε
        import math
        sec_sq = 1 / (math.cos(self.val) ** 2)
        return DualNumber(
            math.tan(self.val),
            sec_sq * self.deriv
        )

    def log(self):
        """TODO: Implement this function"""
        # log(a + bε) = log(a) + (1/a)*b*ε
        import math
        return DualNumber(
            math.log(self.val),
            self.deriv / self.val
        )

    def exp(self):
        """TODO: Implement this function"""
        # exp(a + bε) = exp(a) + exp(a)*b*ε
        import math
        exp_val = math.exp(self.val)
        return DualNumber(
            exp_val,
            exp_val * self.deriv
        )


def _deriv(func, x):
    """
    Calculates first (partial) derivative of ``func`` at ``x``

    Parameters
    ----------
    func : callable
        Function to differentiate
    x : float
        Point, at which, the derivative will be evaluated

    Returns
    _______
    float
        First partial derivative of ``func`` at ``x``

    """
    funcdual = func(DualNumber(x, 1.0))

    if isinstance(funcdual, DualNumber):
        return funcdual.deriv

    return 0.0


def _diff_g(g, g_prms, coords, indices, wrt):
    """
    Computes derivative of metric elements

    Parameters
    ----------
    g : callable
        Metric (Contravariant) Function
    g_prms : array_like
        Tuple of parameters to pass to the metric
        E.g., ``(a,)`` for Kerr
    coords : array_like
        4-Position
    indices : array_like
        2-tuple, containing indices, indexing a metric
        element, whose derivative will be calculated
    wrt : int
        Coordinate, with respect to which, the derivative
        will be calculated
        Takes values from ``[0, 1, 2, 3]``

    Returns
    -------
    float
        Value of derivative of metric element at ``coords``

    Raises
    ------
    ValueError
        If ``wrt`` is not in [1, 2, 3, 4]
        or ``len(indices) != 2``

    """
    if wrt not in [0, 1, 2, 3]:
        raise ValueError(f"wrt takes values from [0, 1, 2, 3]. Supplied value: {wrt}")

    if len(indices) != 2:
        raise ValueError("indices must be a 2-tuple containing indices for the metric.")

    dual_coords = [
        DualNumber(coords[0], 0.0),
        DualNumber(coords[1], 0.0),
        DualNumber(coords[2], 0.0),
        DualNumber(coords[3], 0.0),
    ]

    # Coordinate, against which, derivative will be propagated
    dual_coords[wrt].deriv = 1.0

    return _deriv(lambda q: g(dual_coords, *g_prms)[indices], coords[wrt])


def _jacobian_g(g, g_prms, coords, wrt):
    """
    Part of Jacobian of Metric

    Parameters
    ----------
    g : callable
        Metric (Contravariant) Function
    g_prms : array_like
        Tuple of parameters to pass to the metric
        E.g., ``(a,)`` for Kerr
    coords : array_like
        4-Position
    wrt : int
        Coordinate, with respect to which, the derivative
        will be calculated
        Takes values from ``[0, 1, 2, 3]``

    Returns
    -------
    numpy.ndarray
        Value of derivative of metric elements,
        w.r.t a particular coordinate, at ``coords``

    """
    J = np.zeros((4, 4))

    for i in range(4):
        for j in range(4):
            if i <= j:
                J[i, j] = _diff_g(g, g_prms, coords, (i, j), wrt)

    J = J + J.T - np.diag(np.diag(J))

    return J
