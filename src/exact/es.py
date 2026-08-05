"""@brief Implements the exact solution to the control problem from the example
Exact from the paper

Baraldi, Manns, Moesezahl, and Severitt. "Randomization and performance improvement
for integer optimal control with total variation regularization" (2026).
"""

from functools import cached_property
import numpy as np
from sympy import Piecewise, symbols, sqrt, plot, exp, lambdify, diff
from sympy.abc import x, y
from sympy.plotting import plot3d
from sympy.printing import ccode


class ExactSolution:
    """@brief Provides means to compute the data, that is, desired state and
    right-hand side source term f so that the ball with radius $0.5$ centered
    at $(1,1)$ is the optimal solution (before discretization) to the control
    problem in the example Exact from Baraldi, Manns, Moesezahl, and Severitt
    2026. The implementation is done using sympy expressions and implements the
    formal derivations and equations from section 4.4.2 in 

    Annika Schiemann. "Integer Optimization with Total Variation Regularization"
    PhD Thesis, TU Dortmund (2024).
    """
    
    def __init__(self, nu, alpha):
        """@brief Constructor of the ExactSolution class

        @param self Self.
        @param nu Scaling coefficient for the Laplacian in the PDE.
        @param alpha Scaling coefficient for the TV-regularization.
        @return Nothing.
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
        """@brief Computes and caches the coefficients for the order 8
        polynomial that is used for the function $\\Psi$; see section 4.4.2 in
        Schiemann 2024; from the prescribed conditions on the function values
        and its first three derivatives.

        @param self Self.
        @return 1D np.array with 9 entries containing the coefficients of
        the monomial terms from order 0 to 8.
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
        """@brief Evaluate the polynomial function $\\Psi$; see section 4.4.2 in
        Schiemann 2024; at the given real number x

        @param self Self.
        @param x Real input.
        @return $\\Psi(x)$.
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
        """@brief Computes and stores callable expression (via sympy.lambdify)
        for the desired state u_d and the source term f.

        @param self Self.
        @return Nothing.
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

        # desired state u_d for tracking-type objective
        ud = u_fun + self._nu * p_laplacian - p
        self._ud_lbd = lambdify([x,y], ud, "numpy")

        # source term f for right-hand side of PDE
        f = -self._nu * u_laplacian + u_fun - w
        self._f_lbd = lambdify([x,y], f, "numpy")
    
    @cached_property
    def f_lbd(self):
        """@brief Caches the construction of the source term f.

        @param self Self.
        @return Callable for the source term f.
        """
        
        if self._f_lbd is None:
            self._compute()
        return self._f_lbd

    @cached_property
    def ud_lbd(self):
        """@brief Caches the construction of the desired state u_d.

        @param self Self.
        @return Callable for the desired state u_d.
        """
        
        if self._ud_lbd is None:
            self._compute()
        return self._ud_lbd
