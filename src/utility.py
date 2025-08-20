import numpy as np

from dolfinx import fem, mesh
from scipy.sparse import csr_matrix


def assemble_vec(a):
    V = fem.petsc.create_vector(a)
    fem.petsc.assemble_vector(V, a)
    V.assemble()
    return V.getArray()


def assemble_csr(a, bcs=[]):
    A = fem.petsc.create_matrix(a)
    fem.petsc.assemble_matrix(A, a, bcs=bcs)
    A.assemble()
    return csr_matrix(A.getValuesCSR()[::-1], shape=A.size)


class RT0RectangleDofMap:
    # It is assumed that the passed function space is created on a rectangular
    # mesh (created with dolfinx.mesh.create_rectangle).
    def __init__(self, RT0):
        facet_dim = 1
        facets = mesh.locate_entities(
            RT0.mesh, facet_dim, lambda x: np.full((x.shape[1],), True)
        )
        n_facets = facets.size
        h_facets = RT0.mesh.h(facet_dim, np.arange(n_facets))

        dofs = np.zeros((n_facets,), dtype=np.int32)
        facets = np.arange(n_facets, dtype=np.int32)
        for i in range(n_facets):
            dofs[i] = fem.locate_dofs_topological(
                RT0, facet_dim, entities=np.array([i])
            )
        facet2dof_mat = csr_matrix(
            (np.ones((n_facets,), dtype=np.int32), (dofs, facets))
        )
        self.dof_list = RT0.dofmap.list
        self.dof_h = facet2dof_mat @ h_facets
