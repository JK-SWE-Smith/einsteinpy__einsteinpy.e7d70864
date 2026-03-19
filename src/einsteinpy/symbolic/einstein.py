import sympy

from einsteinpy.symbolic.helpers import _change_name
from einsteinpy.symbolic.ricci import RicciScalar, RicciTensor
from einsteinpy.symbolic.tensor import BaseRelativityTensor, _change_config


class EinsteinTensor(BaseRelativityTensor):
    """
    Class for defining Einstein Tensor
    """

    def __init__(
        self, arr, syms, config="ll", parent_metric=None, name="EinsteinTensor"
    ):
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
        parent_metric : ~einsteinpy.symbolic.metric.MetricTensor or None
            Corresponding Metric for the Einstein Tensor.
            Defaults to None.
        name : str
            Name of the Tensor. Defaults to "EinsteinTensor".

        Raises
        ------
        TypeError
            Raised when arr is not a list or sympy Array
        TypeError
            syms is not a list or tuple
        ValueError
            config has more or less than 2 indices

        """
        super(EinsteinTensor, self).__init__(
            arr=arr, syms=syms, config=config, parent_metric=parent_metric, name=name
        )
        self._order = 2
        if not len(config) == self._order:
            raise ValueError("config should be of length {}".format(self._order))

    @classmethod
    def from_metric(cls, metric):
        t_ricci = RicciTensor.from_metric(metric)
        r_scalar = RicciScalar.from_riccitensor(t_ricci, t_ricci.parent_metric)
        einstein_tensor = (
            t_ricci.tensor() - (1 / 2) * metric.lower_config().tensor() * r_scalar.expr
        )
        return cls(
            einstein_tensor,
            metric.syms,
            config="ll",
            parent_metric=t_ricci.parent_metric,
        )

    def change_config(self, newconfig="ul", metric=None):
        """
        Changes the index configuration(contravariant/covariant)

        Parameters
        ----------
        newconfig : str
            Specify the new configuration. Defaults to 'ul'
        metric : ~einsteinpy.symbolic.metric.MetricTensor or None
            Parent metric tensor for changing indices.
            Already assumes the value of the metric tensor from which it was initialized if passed with None.
            Compulsory if somehow does not have a parent metric. Defaults to None.

        Returns
        -------
        ~einsteinpy.symbolic.einstein.EinsteinTensor
            New tensor with new configuration. Defaults to 'ul'

        Raises
        ------
        Exception
            Raised when a parent metric could not be found.

        """
        if metric is None:
            metric = self._parent_metric
        if metric is None:
            raise Exception("Parent Metric not found, can't do configuration change")
        new_tensor = _change_config(self, metric, newconfig)
        new_obj = EinsteinTensor(
            new_tensor,
            self.syms,
            config=self.config,
            parent_metric=metric,
            name=_change_name(self.name, context="__" + newconfig),
        )
        return new_obj

    def lorentz_transform(self, transformation_matrix):
        """
        Performs a Lorentz transform on the tensor.

        Parameters
        ----------
            transformation_matrix : ~sympy.tensor.array.dense_ndim_array.ImmutableDenseNDimArray or list
                Sympy Array or multi-dimensional list containing Sympy Expressions

        Returns
        -------
            ~einsteinpy.symbolic.einstein.EinsteinTensor
                lorentz transformed tensor

        """
        from sympy import TensorProduct, tensorcontraction, tensorproduct
        from sympy.tensor.array import Array
    
        # Convert to sympy array if needed
        if not isinstance(transformation_matrix, Array):
            transformation_matrix = Array(transformation_matrix)
    
        # Get the tensor data
        tensor_arr = self.tensor()
    
        # Get the inverse (transpose) of the transformation matrix for covariant indices
        # For Lorentz transformations (orthogonal), inverse = transpose
        inverse_transformation = transformation_matrix.transpose()
    
        # Apply transformation based on index configuration
        if self.config == 'uu':
            # Both indices are contravariant (upper)
            # T'^{ij} = Lambda^{i}_{k} Lambda^{j}_{l} T^{kl}
            # First contract over k (index 1 of Lambda with index 0 of T)
            t1 = tensorproduct(transformation_matrix, tensor_arr)
            t2 = tensorcontraction(t1, (0, 2))
            # Then contract over l (index 1 of Lambda with index 0 of result)
            t3 = tensorproduct(transformation_matrix, t2)
            transformed = tensorcontraction(t3, (0, 2))
        elif self.config == 'll':
            # Both indices are covariant (lower)
            # T'_{ij} = Lambda_{k}^{i} Lambda_{l}^{j} T^{kl}
            # Using inverse transpose for covariant transformation
            t1 = tensorproduct(inverse_transformation, tensor_arr)
            t2 = tensorcontraction(t1, (0, 2))
            t3 = tensorproduct(inverse_transformation, t2)
            transformed = tensorcontraction(t3, (0, 2))
        elif self.config == 'ul':
            # First index upper, second index lower
            # T'^{i}_{j} = Lambda^{i}_{k} Lambda_{l}^{j} T^{k}_{l}
            t1 = tensorproduct(transformation_matrix, tensor_arr)
            t2 = tensorcontraction(t1, (0, 2))
            t3 = tensorproduct(inverse_transformation, t2)
            transformed = tensorcontraction(t3, (0, 2))
        elif self.config == 'lu':
            # First index lower, second index upper
            # T'^{i}_{j} = Lambda_{k}^{i} Lambda^{j}_{l} T^{k}_{l}
            t1 = tensorproduct(inverse_transformation, tensor_arr)
            t2 = tensorcontraction(t1, (0, 2))
            t3 = tensorproduct(transformation_matrix, t2)
            transformed = tensorcontraction(t3, (0, 2))
        else:
            raise ValueError(f"Unknown configuration: {self.config}")
    
        return EinsteinTensor(
            transformed,
            self.syms,
            config=self.config,
            parent_metric=self._parent_metric,
            name=self.name,
        )
