import sympy

from einsteinpy.symbolic.helpers import _change_name
from einsteinpy.symbolic.tensor import BaseRelativityTensor


import sympy

from einsteinpy.symbolic.helpers import _change_name
from einsteinpy.symbolic.tensor import BaseRelativityTensor


class MetricTensor(BaseRelativityTensor):
    """
    Class to define a metric tensor for a space-time
    """

    def __init__(self, arr, syms, config='ll', name='GenericMetricTensor'):
        """
        Constructor and Initializer

        Parameters
        ----------
        arr : ~sympy.tensor.array.dense_ndim_array.ImmutableDenseNDimArray or list
            Sympy Array or multi-dimensional list containing Sympy Expressions
        syms : tuple or list
            Tuple of crucial symbols denoting time-axis, 1st, 2nd, and 3rd axis (t,x1,x2,x3)
        config : str
            Configuration of contravariant and covariant indices in tensor. 'u' for upper and 'l' for lower indices. Defaults to 'll'.
        name : str
            Name of the Metric Tensor. Defaults to "GenericMetricTensor".

        Raises
        ------
        TypeError
            Raised when arr is not a list or sympy Array
        TypeError
            syms is not a list or tuple
        ValueError
            config has more or less than 2 indices

        """
        # Validate arr
        if isinstance(arr, list):
            arr = sympy.Array(arr)
        elif not isinstance(arr, sympy.tensor.array.NDimArray):
            raise TypeError("arr must be a list or sympy Array")
        
        # Validate syms
        if not isinstance(syms, (tuple, list)):
            raise TypeError("syms must be a tuple or list")
        
        # Validate config
        if not isinstance(config, str) or len(config) != 2:
            raise ValueError("config must be a string of length 2")
        
        # Call parent initializer
        super().__init__(arr, syms, config, name)

    def change_config(self, newconfig='uu'):
        """
        Changes the index configuration(contravariant/covariant)

        Parameters
        ----------
        newconfig : str
            Specify the new configuration. Defaults to 'uu'

        Returns
        -------
        ~einsteinpy.symbolic.metric.MetricTensor
            New Metric with new configuration. Defaults to 'uu'

        Raises
        ------
        ValueError
            Raised when new configuration is not 'll' or 'uu'.
            This constraint is in place because we are dealing with Metric Tensor.

        """
        if newconfig not in ('ll', 'uu'):
            raise ValueError("newconfig must be 'll' or 'uu'")
        
        if newconfig == self.config:
            return self
        
        # Compute inverse of the metric
        mat = sympy.Matrix(self.array.tolist())
        inv_mat = mat.inv()
        inv_arr = sympy.Array(inv_mat.tolist())
        
        # Create new MetricTensor with new configuration
        return MetricTensor(inv_arr, self.syms, newconfig, self.name)

    def inv(self):
        """
        Returns the inverse of the Metric.
        Returns contravariant Metric if it is originally covariant or vice-versa.

        Returns
        -------
        ~einsteinpy.symbolic.metric.MetricTensor
            New Metric which is the inverse of original Metric.

        """
        if self.config == 'll':
            newconfig = 'uu'
        else:
            newconfig = 'll'
        
        # Compute inverse
        mat = sympy.Matrix(self.array.tolist())
        inv_mat = mat.inv()
        inv_arr = sympy.Array(inv_mat.tolist())
        
        # Create name for inverse metric
        name = "Inverse of " + self.name
        
        return MetricTensor(inv_arr, self.syms, newconfig, name)

    def lower_config(self):
        """
        Returns a covariant instance of the given metric tensor.

        Returns
        -------
        ~einsteinpy.symbolic.metric.MetricTensor
            same instance if the configuration is already lower or
            inverse of given metric if configuration is upper

        """
        if self.config == 'll':
            return self
        else:
            return self.inv()

    def lorentz_transform(self, transformation_matrix):
        """
        Performs a Lorentz transform on the tensor.

        Parameters
        ----------
            transformation_matrix : ~sympy.tensor.array.dense_ndim_array.ImmutableDenseNDimArray or list
                Sympy Array or multi-dimensional list containing Sympy Expressions

        Returns
        -------
            ~einsteinpy.symbolic.metric.MetricTensor
                lorentz transformed tensor

        """
        # Convert transformation_matrix to SymPy Matrix
        if isinstance(transformation_matrix, list):
            transformation_matrix = sympy.Array(transformation_matrix)
        
        if isinstance(transformation_matrix, sympy.tensor.array.NDimArray):
            L = sympy.Matrix(transformation_matrix.tolist())
        else:
            L = transformation_matrix
        
        g = sympy.Matrix(self.array.tolist())
        
        if self.config == 'll':
            # Covariant transformation: L * g * L^T
            new_g = L * g * L.T
        else:
            # Contravariant transformation: L^{-1}^T * g * L^{-1}
            L_inv = L.inv()
            new_g = L_inv.T * g * L_inv
        
        new_arr = sympy.Array(new_g.tolist())
        
        return MetricTensor(new_arr, self.syms, self.config, self.name)
