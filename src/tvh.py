import logging
import numpy as np
import scipy as sp

from functools import cached_property
from pathlib import Path

from dolfinx import fem, mesh
from mpi4py import MPI

from tv import TV

# TVh class handling TVh regularization in 2D. The theory is laid out in
# Schiemann, Annika, and Paul Manns. "Discretization of total variation in
# optimization with integrality constraints." SIAM Journal on Numerical Analysis 
# 63.1 (2025): 437-460.
class TVh:
    # Creates rectangular axis-aligned control grid of rectangular axis-aligned 
    # discretization cells.
    def __init__(self, tve, nx, ny, log_dir_prefix, log_level=logging.INFO):
        assert isinstance(tve, TV)
        self._tve = tve
        self._nx = nx
        self._ny = ny

        self._setup_logging(log_dir_prefix, log_level)
        self._setup_mesh()
        self._DG0 = fem.functionspace(self._mesh, ("DG", 0))

    def _setup_logging(self, log_dir_prefix, log_level):
        path = Path.cwd() / log_dir_prefix
        path.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger("tvh")
        self._log_file_handler = logging.FileHandler(
            str(path / "tvh.log"), mode="a"
        )
        self._log_file_handler.setLevel(log_level)
        self._log_file_handler.setFormatter(
            logging.Formatter('%(name)s:%(message)s')
        )    
        self._logger.addHandler(self._log_file_handler)            
        self._logger.setLevel(log_level)
        self._logger.propagate = False

    def _setup_mesh(self):
        assert self._tve._nx >= self._nx and self._tve._nx % self._nx == 0
        assert self._tve._ny >= self._ny and self._tve._ny % self._ny == 0
        pt_bottom_left = np.array([self._tve._xlim[0], self._tve._ylim[0]])
        pt_top_right = np.array([self._tve._xlim[1], self._tve._ylim[1]])
        self._mesh = mesh.create_rectangle(
            MPI.COMM_WORLD,
            points=((pt_bottom_left, pt_top_right)),
            n=(self._nx, self._ny),
            cell_type=mesh.CellType.quadrilateral
        )
        self._mesh.topology.create_connectivity(
            self._mesh.topology.dim, self._mesh.topology.dim
        ) 


tve = TV(np.array([0.,1.]), np.array([-1.,1.]), 128, 256, ".")
tvh = TVh(tve, 32, 16, ".")