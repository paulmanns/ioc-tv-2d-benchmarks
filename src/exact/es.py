"""@brief TODO: module documentation.

"""

from functools import cached_property
import numpy as np
from sympy import Piecewise, symbols, sqrt, plot, exp, lambdify, diff
from sympy.abc import x, y
# from sympy.vector import divergence, laplacian, gradient
from sympy.plotting import plot3d
from sympy.printing import ccode


class ExactSolution:
    """@brief TODO: describe class.
    """
    
    def __init__(self, nu, alpha):
        """@brief TODO: describe function.

        @param self TODO.
        @param nu TODO.
        @param alpha TODO.
        @return TODO.
        """
        
        self._nu = nu
        self._alpha = alpha

        self._center = 1.
        self._rho1 = 1/32
        self._rho2 = 0.5*self._center
        self._rho3 = 2*self._rho2 - self._rho1
        self._rho = self._rho2 - self._rho1
        assert self._rho == self._rho3 - self._rho2
        self._eps = 1e-4

        self._f_lbd = None
        self._ud_lbd = None

    @cached_property
    def _coeffs(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        n = 9
        A = np.zeros((n,n))
        for i in range(0,n):
            # values of the polynomial function
            A[0,i] = self._rho1**i
            A[1,i] = self._rho2**i
            A[2,i] = self._rho3**i
            # first derivative
            A[3,i] = i*self._rho1**(i-1)
            A[4,i] = i*self._rho3**(i-1)
            # second derivative
            A[5,i] = i*(i-1)*self._rho1**(i-2)
            A[6,i] = i*(i-1)*self._rho3**(i-2)
            # thrid derivative
            A[7,i] = i*(i-1)*(i-2)*self._rho1**(i-3)
            A[8,i] = i*(i-1)*(i-2)*self._rho3**(i-3)
        b = np.array([0,1,0,0,0,0,0,0,0])
        coeffs = np.linalg.solve(a=A, b=b)
        return coeffs

    def _psi_polynomial(self, x):
        """@brief TODO: describe function.

        @param self TODO.
        @param x TODO.
        @return TODO.
        """
        
        return self._coeffs[0] \
            + self._coeffs[1]*x**1 \
            + self._coeffs[2]*x**2 \
            + self._coeffs[3]*x**3 \
            + self._coeffs[4]*x**4 \
            + self._coeffs[5]*x**5 \
            + self._coeffs[6]*x**6 \
            + self._coeffs[7]*x**7 \
            + self._coeffs[8]*x**8
    
    def _compute(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        plot_graphs = False

        if plot_graphs == True:
            import matplotlib.pyplot as plt
            x = np.linspace(self._rho1, self._rho3, 100)
            plt.plot(x, self._psi_polynomial(x))
            plt.show()
        
        x = symbols('x')
        y = symbols('y')

        l2norm = sqrt(x**2 + y**2)

        psi_poly = Piecewise((0, x < self._rho1),
                             (0, x > self._rho3),
                             (self._psi_polynomial(x), True))

        if plot_graphs == True:
            plot(psi_poly, (x, 0, self._center))

        psi_bump = Piecewise((exp(1)*exp(-1/(1-((x-self._rho2)/self._rho)**2)),
                              abs(x - self._rho2) < self._rho),
                             (0, True))

        if plot_graphs == True:
            plot(psi_bump, (x, 0, self._center))

        # psi
        psi = psi_poly
        psi_l2norm = psi.subs(x, l2norm)
        psi_lbd = lambdify(x, psi, "numpy")

        # phi
        phi_0_1 = Piecewise((-psi_l2norm*x / l2norm, 
                             sqrt(x**2+y**2) > self._eps),
                            (0, True))
        phi_0_2 = Piecewise((-psi_l2norm*y/l2norm,
                             sqrt(x**2+y**2) > self._eps),
                            (0, True))
        phi_1 = phi_0_1.subs(x, x - self._center)
        phi_1 = phi_1.subs(y, y - self._center)
        phi_2 = phi_0_2.subs(x, x - self._center)
        phi_2 = phi_2.subs(y, y - self._center)
        phi = [phi_1, phi_2]
        phi_lbd = lambdify([x,y], phi, "numpy")

        # div phi
        phi_div = diff(phi_1, x) + diff(phi_2, y)
        phi_div_lbd = lambdify([x,y], phi_div, "numpy")

        # p
        p = self._alpha * phi_div
        self._p_lbd = lambdify([x,y], p, "numpy")

        p_laplacian = diff(p, x, x) + diff(p, y, y)

        # w
        w = Piecewise(
            (0, sqrt((self._center-x)**2+(self._center-y)**2) > self._rho2), 
            (1, sqrt((self._center-x)**2+(self._center-y)**2) <= self._rho2))  
        self._w_lbd = lambdify([x,y], w, "numpy")

        # u
        u_fun = -2.*x**2*(2*self._center - x)**2*y**2*(2*self._center - y)**2
        self._u_fun_lbd = lambdify([x,y], u_fun, "numpy")
        if plot_graphs == True:
            plot3d(u_fun, (x,0,2), (y,0,2))

        u_laplacian = diff(u_fun, x, x) + diff(u_fun, y, y)
        u_laplacian_lbd = lambdify([x,y], u_laplacian, "numpy")

        # ud
        ud = u_fun + self._nu * p_laplacian - p
        self._ud_lbd = lambdify([x,y], ud, "numpy")

        # function f
        f = -self._nu * u_laplacian + u_fun - w
        self._f_lbd = lambdify([x,y], f, "numpy")
    
    @cached_property
    def f_lbd(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        if self._f_lbd is None:
            self._compute()
        return self._f_lbd

    @cached_property
    def ud_lbd(self):
        """@brief TODO: describe function.

        @param self TODO.
        @return TODO.
        """
        
        if self._ud_lbd is None:
            self._compute()
        return self._ud_lbd
