import warnings

import numpy as np
from astropy import units as u
from scipy.integrate import fixed_quad
from scipy.interpolate import interp1d
from scipy.optimize import newton


import warnings
import numpy as np
from astropy import units as u
from scipy.integrate import fixed_quad
from scipy.interpolate import interp1d
from scipy.optimize import newton


# Constants
G = 6.67430e-11  # m^3 kg^-1 s^-2
c = 299792458  # m/s


class Shadow:
    """
    Class for plotting the shadow of Schwarzschild Black Hole surrounded by a
    thin accreting emission disk as seen by a distant observer.
    """

    @u.quantity_input(mass=u.kg, fov=u.km)
    def __init__(self, mass, n_rays, fov, limit=0.001):
        """Initialize the Shadow class with black hole mass and observation parameters."""
        self.mass = mass
        self.n_rays = n_rays
        self.fov = fov.to(u.m)  # Convert to meters
        self.limit = limit
        
        # Compute Schwarzschild radius: r_s = 2GM/c^2
        self.r_s = 2 * G * self.mass.value / c**2
        
        # Critical impact parameter for Schwarzschild black hole
        # b_crit = 3*sqrt(3)*GM/c^2 = 3*sqrt(3)*r_s/2
        self.b_crit = 3 * np.sqrt(3) * self.r_s / 2
        
        # Compute impact parameters
        self.b = self._compute_B()
        
        # Default observer inclination (edge-on)
        self.inclination = np.pi / 2  # 90 degrees
        
        # Disk parameters
        self.r_inner = 3 * self.r_s  # ISCO for Schwarzschild
        self.r_outer = 15 * self.r_s  # Outer radius of disk
        
        # Intensity profile power law index
        self.q = 3  # I ~ r^-q
        
        # Store intensity arrays
        self.intensity_blue = None
        self.intensity_red = None
        self.intensity_smooth = None

    def _compute_B(self):
        """
        Returns an array of impact parameters
        """
        # Create array of impact parameters from -fov to +fov
        b = np.linspace(-self.fov.value, self.fov.value, self.n_rays)
        return b

    def _root_equation(self, r_tp, i):
        """
        Returns the root of the equation for ``r_tp`` (turning points) for some impact parameter
        
        The equation is: b^2 = r^3 / (r - r_s)
        Rearranged: b^2 * (r - r_s) - r^3 = 0
        """
        b = self.b[i]
        return b**2 * (r_tp - self.r_s) - r_tp**3

    def _intensity_blue_sch(self, r, b):
        """
        Returns the integrand for the blue shifted intensity to be integrated.
        Reference : Cosimo Bambi, 10.1103/PhysRevD.87.107501
        """
        # Avoid division by zero or complex values
        if r <= self.r_s:
            return 0
        
        # Gravitational redshift factor
        g_grav = np.sqrt(1 - self.r_s / r)
        
        # Doppler shift factor (approaching side)
        # For blue shift, we assume the disk is moving towards the observer
        v = np.sqrt(G * self.mass.value / r)
        beta = v / c
        
        # Doppler factor: g = 1 / sqrt(1 - beta * cos_theta)
        # For maximum blue shift, cos_theta = 1
        doppler = 1.0 / np.sqrt(1 - beta * np.sin(self.inclination))
        
        # Total redshift factor
        g = g_grav * doppler
        
        # Intensity profile: I ~ r^-q * g^4 (for blackbody)
        I = r**(-self.q) * g**4
        
        return I

    def _intensity_red_sch(self, r, b):
        """
        Returns the integrand for the red shifted intensity to be integrated.
        Reference : Cosimo Bambi, 10.1103/PhysRevD.87.107501
        """
        # Avoid division by zero or complex values
        if r <= self.r_s:
            return 0
        
        # Gravitational redshift factor
        g_grav = np.sqrt(1 - self.r_s / r)
        
        # Doppler shift factor (receding side)
        # For red shift, we assume the disk is moving away from the observer
        v = np.sqrt(G * self.mass.value / r)
        beta = v / c
        
        # Doppler factor: g = 1 / sqrt(1 - beta * cos_theta)
        # For maximum red shift, cos_theta = -1
        doppler = 1.0 / np.sqrt(1 + beta * np.sin(self.inclination))
        
        # Total redshift factor
        g = g_grav * doppler
        
        # Intensity profile: I ~ r^-q * g^4 (for blackbody)
        I = r**(-self.q) * g**4
        
        return I

    def _intensity(self):
        """
        Returns an array of the integrated values using ~scipy.integrate.quadrature as the
        intensities for the blue shifted and red shifted rays above the critical impact paratmeter
        from the distance to the emitter
        """
        n = len(self.b)
        intensity_blue = np.zeros(n)
        intensity_red = np.zeros(n)
        
        for i in range(n):
            b = self.b[i]
            
            # Only compute for impact parameters above critical
            if abs(b) > self.b_crit:
                # Find the turning point
                try:
                    # Initial guess for turning point
                    r_guess = 10 * self.r_s
                    r_tp = newton(self._root_equation, r_guess, args=(i,))
                    
                    # The ray will hit the disk between the turning point and infinity
                    # For b > 0, it's the approaching side (blue shift)
                    # For b < 0, it's the receding side (red shift)
                    
                    if b > 0:
                        # Blue shift side
                        r_start = max(r_tp, self.r_inner)
                        if r_start < self.r_outer:
                            I, _ = fixed_quad(self._intensity_blue_sch, r_start, self.r_outer, args=(b,))
                            intensity_blue[i] = I
                    else:
                        # Red shift side
                        r_start = max(r_tp, self.r_inner)
                        if r_start < self.r_outer:
                            I, _ = fixed_quad(self._intensity_red_sch, r_start, self.r_outer, args=(b,))
                            intensity_red[i] = I
                            
                except:
                    # If Newton fails, set intensity to 0
                    pass
        
        self.intensity_blue = intensity_blue
        self.intensity_red = intensity_red
        return intensity_blue, intensity_red

    def _intensity_from_event_horizon(self):
        """
        Returns an array of the integrated values using ~scipy.integrate.quadrature as the
        intensities for the blue shifted and red shifted rays below the critical impact paratmeter
        from the event horizon to the distance given.
        """
        n = len(self.b)
        intensity_blue = np.zeros(n)
        intensity_red = np.zeros(n)
        
        for i in range(n):
            b = self.b[i]
            
            # For impact parameters below critical, the ray falls into the black hole
            # We might still see some emission from the very inner region before it falls in
            if abs(b) < self.b_crit:
                r_start = self.r_s * 1.01  # Just above event horizon
                r_end = self.r_inner  # ISCO
                
                if b > 0:
                    # Blue shift
                    I, _ = fixed_quad(self._intensity_blue_sch, r_start, r_end, args=(b,))
                    intensity_blue[i] = I
                else:
                    # Red shift
                    I, _ = fixed_quad(self._intensity_red_sch, r_start, r_end, args=(b,))
                    intensity_red[i] = I
        
        # Update the intensity arrays
        if self.intensity_blue is None:
            self.intensity_blue = intensity_blue
            self.intensity_red = intensity_red
        else:
            self.intensity_blue += intensity_blue
            self.intensity_red += intensity_red
            
        return intensity_blue, intensity_red

    def smoothen(self, points=500):
        """
        Sets the interpolated values for the intensities for smoothening of the plot
        using ~scipy.interpolate.interp1d
        """
        # First compute the intensities if not already done
        if self.intensity_blue is None or self.intensity_red is None:
            self._intensity()
            self._intensity_from_event_horizon()
        
        # Create smooth b values
        b_smooth = np.linspace(self.b.min(), self.b.max(), points)
        
        # Interpolate the intensities
        # Combine blue and red intensities (they should cover different parts of b)
        total_intensity = self.intensity_blue + self.intensity_red
        
        # Create interpolator
        f = interp1d(self.b, total_intensity, kind='cubic', fill_value=0, bounds_error=False)
        
        self.intensity_smooth = f(b_smooth)
        self.b_smooth = b_smooth
        
        return self.b_smooth, self.intensity_smooth
