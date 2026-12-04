import numpy as np

import dgamore.config as config
from dgamore import local_sde
from dgamore.bubble_gen import BubbleGenerator
from dgamore.greens_function import GreensFunction
from dgamore.interaction import LocalInteraction
from dgamore.local_four_point import LocalFourPoint
from dgamore.n_point_base import SpinChannel


def _random_local_problem(n_bands=3, niw=4, nvc=4, nvs=3, beta=2.0, seed=1):
    """A random local problem without orbital symmetry: a generic U tensor, a Green's function with off-diagonal
    orbital elements and a random irreducible vertex on the core box, so no symmetry hides a wrong orbital order."""
    rng = np.random.default_rng(seed)
    config.sys.beta = beta
    config.box.niw_core, config.box.niv_core, config.box.niv_shell = niw, nvc, nvs
    config.box.niv_full = nvc + nvs
    u_loc = LocalInteraction(rng.normal(size=(n_bands,) * 4) + 1j * rng.normal(size=(n_bands,) * 4))
    niv_g = nvc + nvs + niw + 2
    nu = (2 * np.arange(-niv_g, niv_g) + 1) * np.pi / beta
    h = rng.normal(size=(n_bands, n_bands)) + 1j * rng.normal(size=(n_bands, n_bands))
    eye = np.eye(n_bands)
    g = np.linalg.inv(1j * nu[:, None, None] * eye - h - 0.3j * np.sign(nu)[:, None, None] * eye)
    giw = GreensFunction(np.moveaxis(g, 0, -1)[None, None, None], calc_filling=False, beta=beta)
    gchi0 = BubbleGenerator.create_generalized_chi0(giw, niw, nvc + nvs, beta)
    shape = (n_bands,) * 4 + (niw + 1, 2 * nvc, 2 * nvc)
    gammas = {
        ch: LocalFourPoint(rng.normal(size=shape) + 1j * rng.normal(size=shape), ch, 1, 2, False, True)
        for ch in (SpinChannel.DENS, SpinChannel.MAGN)
    }
    return u_loc, gchi0, gammas


def test_shell_column_equals_column_of_dense_padded_full_vertex():
    u_loc, gchi0, gammas = _random_local_problem()
    beta, nvc, nvf = config.sys.beta, config.box.niv_core, config.box.niv_full
    gchi0_inv_core = gchi0.cut_niv(nvc).invert().take_vn_diagonal()
    gchi0_diag = gchi0.take_vn_diagonal()
    core = slice(nvf - nvc, nvf + nvc)
    for ch, gamma in gammas.items():
        u_r = u_loc.as_channel(ch)
        padded = np.empty(gamma.mat.shape[:5] + (2 * nvf, 2 * nvf), dtype=complex)
        padded[...] = u_r.mat[..., None, None, None]
        padded[..., core, core] = gamma.mat
        dense = local_sde._solve_full_vertex_dense(LocalFourPoint(padded, ch, 1, 2, False, True), gchi0_diag, beta)

        chi_aux = local_sde.create_auxiliary_chi(gamma, gchi0_inv_core, u_loc)
        vrg = local_sde.create_vrg(chi_aux, gchi0_inv_core)
        chi = local_sde.create_generalized_chi_with_shell_correction(chi_aux.sum_over_all_vn(beta), gchi0, u_loc)
        f_r = local_sde.create_full_vertex_from_gamma(gamma, gchi0_diag, u_loc)
        f_r = local_sde.append_shell_column(f_r, vrg, chi, u_loc)

        assert f_r.mat.shape[-1] == 2 * (nvc + 1)
        scale = np.abs(dense.mat).max()
        # complex64 arithmetic; the core columns stay those of the padded vertex, the appended ones equal every shell column
        assert np.abs(f_r.mat[..., 1:-1] - dense.mat[..., core]).max() < 1e-5 * scale
        for shell_column in (0, nvf - nvc - 1, nvf + nvc, 2 * nvf - 1):
            for appended in (0, -1):
                assert np.abs(f_r.mat[..., appended] - dense.mat[..., shell_column]).max() < 1e-5 * scale
