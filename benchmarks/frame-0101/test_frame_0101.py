"""
Dynamic analysis under uniform excitation of a cantilever.
"""
import sdof
import xara
import numpy as np
import numpy as np
from scipy import linalg as la

dt = 0.01
time = np.arange(0, 10+dt, dt)
F = {
    2: np.sin(2*np.pi*time), # acceleration in y
    3: np.sin(3*np.pi*time), # acceleration in z
    5: np.sin(4*np.pi*time), # rotation about y
}
beta = 0.25
gamma = 0.5


def reference(model):
    M = model.getTangent(m=1)
    K = model.getTangent(k=1)
    C = model.getTangent(c=1)
    dofs = {
        node: model.nodeDOFs(node) for node in model.getNodeTags()
    }
    u, v, a = _integrate_mck_uniform(K, C, M, F, dofs, dt)

    return u



def _integrate_mck_uniform(
    K,
    C,
    M,
    F: dict[int, np.ndarray],
    dofs: dict[int, list[int]],
    dt: float,
    *,
    u0=None,
    v0=None,
    nmodes: int | None = None,
    mass_rtol: float = 1e-12,
    symmetrize: bool = True,
    return_info: bool = False,
    **sdof_kwds,
):
    """
    Relative-response integration of:
        M a + C v + K u = - M * sum_d (r_d * a_d(t))

    Inputs:
      K,C,M: (n x n) arrays
      F: {dir(1..6): ground_accel_time_series}
      dofs: {node_tag: [i1,i2,i3,i4,i5,i6]} global dof indices for each direction
      dt: time step (constant)

    Massless DOFs:
      If M is semidefinite (e.g. massless rotations), DOFs with ~zero mass rows are
      statically condensed using K before modal analysis.

    Returns:
      (u, v, a) arrays of shape (n_dof, n_steps) for relative displacement/velocity/accel.

    """

    def _sym(A: np.ndarray) -> np.ndarray:
        return 0.5 * (A + A.T)


    def _massful_mask(M: np.ndarray, rtol: float) -> np.ndarray:
        """
        Heuristic: a DOF is "massless" if its row 1-norm in M is ~0.
        Works for lumped-mass (rotations massless) and most semidefinite cases.
        """
        row_norm = np.sum(np.abs(M), axis=1)
        mmax = float(np.max(row_norm)) if row_norm.size else 0.0
        if mmax == 0.0:
            return np.zeros(M.shape[0], dtype=bool)
        return row_norm > (rtol * mmax)


    def _static_condensation_P(K: np.ndarray, idx_dyn: np.ndarray, idx_stat: np.ndarray) -> np.ndarray:
        """
        Builds a transformation u = P q where q are the retained (massful) DOFs,
        and massless DOFs are statically condensed via K_ss u_s + K_sd u_d = 0.

        If there are no massless DOFs, P = I.
        """
        n = K.shape[0]
        nd = idx_dyn.size
        if idx_stat.size == 0:
            return np.eye(n)

        K_ss = K[np.ix_(idx_stat, idx_stat)]
        K_sd = K[np.ix_(idx_stat, idx_dyn)]  # (ns x nd)

        # Solve K_ss T = -K_sd, so u_s = T u_d.
        try:
            T = -la.solve(K_ss, K_sd, assume_a="sym")
        except la.LinAlgError:
            T = -la.lstsq(K_ss, K_sd)[0]

        P = np.zeros((n, nd), dtype=float)
        P[idx_dyn, np.arange(nd)] = 1.0
        P[idx_stat, :] = T
        return P


    def _generalized_modes(K: np.ndarray, M: np.ndarray, nmodes: int | None, rtol: float):
        """
        Returns (w2, Phi) where K Phi = M Phi diag(w2) and Phi^T M Phi = I.

        Tries scipy.linalg.eigh(K, M). If M is not SPD, falls back to a PSD-safe
        whitening method based on eig(M).
        """
        try:
            w2, Phi = la.eigh(K, M)
            w2 = np.real_if_close(w2, tol=1000)
            Phi = np.real_if_close(Phi, tol=1000)
        except la.LinAlgError:
            Ms = _sym(M)
            Ks = _sym(K)
            s, U = la.eigh(Ms)
            smax = float(np.max(np.abs(s))) if s.size else 0.0
            if smax == 0.0:
                raise ValueError("Mass matrix is numerically zero; no dynamic modes exist.")

            keep = s > (rtol * smax)
            if not np.any(keep):
                raise ValueError("Mass matrix has no positive eigenvalues above tolerance.")

            U = U[:, keep]
            s = s[keep]
            W = U / np.sqrt(s)  # columns scaled so W^T M W = I

            Kt = _sym(W.T @ Ks @ W)
            w2, Y = la.eigh(Kt)
            Phi = W @ Y

        order = np.argsort(w2)
        w2 = w2[order]
        Phi = Phi[:, order]

        if nmodes is not None:
            nm = int(nmodes)
            if nm < 1:
                raise ValueError("nmodes must be >= 1")
            nm = min(nm, Phi.shape[1])
            w2 = w2[:nm]
            Phi = Phi[:, :nm]

        return w2, Phi


    def _build_influence_matrix(dofs: dict[int, list[int]], ndof: int, dirs: list[int]) -> np.ndarray:
        """
        R[:,j] is the influence vector for direction dirs[j].
        For each node in dofs, sets R[dof_index, j] = 1.
        """
        R = np.zeros((ndof, len(dirs)), dtype=float)
        for j, d in enumerate(dirs):
            col = R[:, j]
            for _, idxs in dofs.items():
                col[idxs[d - 1]] = 1.0
        return R


    K = np.asarray(K, dtype=float)
    C = np.asarray(C, dtype=float)
    M = np.asarray(M, dtype=float)

    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError("K must be a square 2D array.")
    n = K.shape[0]
    if C.shape != (n, n) or M.shape != (n, n):
        raise ValueError("C and M must have the same shape as K.")
    if not (dt > 0.0):
        raise ValueError("dt must be positive.")
    if not isinstance(F, dict) or len(F) == 0:
        raise ValueError("F must be a non-empty dict {direction:int -> array}.")

    if symmetrize:
        K = _sym(K)
        C = _sym(C)
        M = _sym(M)

    dirs = sorted(F.keys())
    a_list = [np.asarray(F[d], dtype=float).ravel() for d in dirs]
    nt = int(a_list[0].size)
    for a in a_list[1:]:
        if a.size != nt:
            raise ValueError("All excitation arrays in F must have the same length.")
    A = np.vstack(a_list)  # (n_dirs x nt)

    # Identify and condense massless DOFs.
    mask_dyn = _massful_mask(M, rtol=mass_rtol)
    idx_dyn = np.nonzero(mask_dyn)[0]
    idx_stat = np.nonzero(~mask_dyn)[0]

    if idx_dyn.size == 0:
        u = np.zeros((n, nt), dtype=float)
        v = np.zeros_like(u)
        a = np.zeros_like(u)
        return (u, v, a, {}) if return_info else (u, v, a)

    P = _static_condensation_P(K, idx_dyn, idx_stat)

    Mr = P.T @ M @ P
    Kr = P.T @ K @ P
    Cr = P.T @ C @ P

    # Modal basis on condensed system.
    w2, Phi_r = _generalized_modes(Kr, Mr, nmodes=nmodes, rtol=mass_rtol)
    nm = Phi_r.shape[1]

    # Modal damping (classical assumed).
    Cm = Phi_r.T @ Cr @ Phi_r
    c_modal = np.diag(Cm).astype(float)

    # Build effective modal forcing: f_i(t) = -sum_d Gamma_{i,d} a_d(t)
    R = _build_influence_matrix(dofs, n, dirs)          # (n x n_dirs)
    B = P.T @ (M @ R)                                  # (n_red x n_dirs)
    Gamma = Phi_r.T @ B                                # (nm x n_dirs)
    f_modal = -(Gamma @ A)                             # (nm x nt)

    # Project physical initial conditions to modal space, if provided.
    if u0 is None:
        y0 = np.zeros(nm, dtype=float)
    else:
        u0 = np.asarray(u0, dtype=float).ravel()
        if u0.size != n:
            raise ValueError("u0 must have length n_dof.")
        y0 = Phi_r.T @ (P.T @ (M @ u0))

    if v0 is None:
        yd0 = np.zeros(nm, dtype=float)
    else:
        v0 = np.asarray(v0, dtype=float).ravel()
        if v0.size != n:
            raise ValueError("v0 must have length n_dof.")
        yd0 = Phi_r.T @ (P.T @ (M @ v0))

    # Integrate each modal SDOF.
    Y = np.empty((nm, nt), dtype=float)
    Yd = np.empty((nm, nt), dtype=float)
    Ydd = np.empty((nm, nt), dtype=float)

    for i in range(nm):
        ui, vi, ai = sdof.integrate(
            f_modal[i],
            dt=dt,
            k=float(w2[i]),
            c=float(c_modal[i]),
            m=1.0,
            u0=float(y0[i]),
            v0=float(yd0[i]),
            **sdof_kwds,
        )
        Y[i, :] = ui
        Yd[i, :] = vi
        Ydd[i, :] = ai

    # Back to physical coordinates.
    ur = Phi_r @ Y
    vr = Phi_r @ Yd
    ar = Phi_r @ Ydd

    u = P @ ur
    v = P @ vr
    a = P @ ar

    if not return_info:
        return u, v, a

    info = {
        "dirs": dirs,
        "idx_dyn": idx_dyn,
        "idx_stat": idx_stat,
        "P": P,
        "w2": w2,
        "Phi_red": Phi_r,
        "Phi_full": P @ Phi_r,
        "Gamma": Gamma,
        "c_modal": c_modal,
    }
    return u, v, a, info


def create_model(ne, mass_type, element)->xara.Model:
    from xara.benchmarks import Prism 
    shape = {"A": 0.01, "Iy": 1e-6, "Iz": 1e-6, "J": 2e-6}
    material = {"G": 1e4, "E": 2e4}

    prism = Prism(
        length=1.0,
        boundary=((1,1,1,  1,1,1),
                  (0,0,0,  0,0,0)),
        section="Elastic",
        shape=shape,
        mass=shape["A"]*1e-3,
        material=material,
        element=element,
        shear=0,
        vertical=3
    )

    return prism.create_model()


def analyze(model, system="BandGen"):
    tip = model.getNodeTags()[-1]

    for dof, series in F.items():
        model.timeSeries("Path", dof, values=series, time=time)
        model.pattern("UniformExcitation", dof, dof, accel=dof)

    model.numberer("RCM")
    model.system(system)
    model.constraints("Transformation")
    model.integrator("Newmark", 0.5, 0.25)
    model.analysis("Transient")

    u = [[0]*6]
    for _ in time:
        assert model.analyze(1, dt) == 0
        u.append(model.nodeDisp(tip))

    return np.array(u)

def test():
    cases = [
        (1, "PrismFrame", "lumped"),
        (4, "PrismFrame", "consistent"),
        (3, "ForceFrame", "lumped"),
        (4, "PrismFrame", "consistent"),
    ]
    for i,(ne, element, mass_type) in enumerate(cases):
        model = create_model(ne=ne, mass_type=mass_type, element=element)

        u_model = analyze(model)

        u_ref = reference(model).T

        print("Model displacements:\n", u_model)
        print("Reference displacements:\n", u_ref)

        tol = 1e-9
        for j, (um, ur) in enumerate(zip(u_model, u_ref)):
            for dof in range(6):
                assert abs(um[dof] - ur[dof]) <= tol, f"Case {i+1} DOF {dof} mismatch at step {j}: model {um[dof]:.6f}, reference {ur[dof]:.6f}, diff {abs(um[dof] - ur[dof]):.2e} > tol {tol:.2e}"


if __name__ == "__main__":
    test()
