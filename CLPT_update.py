import numpy as np

# -----------------------------
# 0) Input (from your message)
# -----------------------------
L = ...  # plate side length [m]
t_ply = ...  # ply thickness [m]
stack_angles_deg = [...]
Nply = len(stack_angles_deg)
h = Nply * t_ply
dT = 0.0 - 110.0  # [K]

# 6x6 stiffness Lc (Voigt order: 11,22,33,12,23,13)
Lc = np.array([...], dtype=float)

A1 = np.array([...], dtype=float)

A2 = np.array([...], dtype=float)

alpha1 = np.array([...], dtype=float)
# alpha1 = np.array([...], dtype=float)
alpha2 = np.array([...], dtype=float)
# alpha2 = np.array([...], dtype=float)


# -------------------------------------------------------
# 1) 3D -> 2D plane-stress reduction for plate (1-3 plane)
#    active p = [11,33,13] -> indices [0,2,5]
#    eliminated o = [22,12,23] -> indices [1,3,4]
# -------------------------------------------------------
def plane_stress_reduce_C(Lc6: np.ndarray) -> np.ndarray:
    p = [0, 2, 5]
    o = [1, 3, 4]
    Cpp = Lc6[np.ix_(p, p)]
    Cpo = Lc6[np.ix_(p, o)]
    Cop = Lc6[np.ix_(o, p)]
    Coo = Lc6[np.ix_(o, o)]
    return Cpp - Cpo @ np.linalg.inv(Coo) @ Cop  # 3x3 for [11,33,13]

Qmat = plane_stress_reduce_C(Lc)

# Use orthotropic-form parameters
Q11 = Qmat[0, 0]
Q22 = Qmat[1, 1]
Q12 = Qmat[0, 1]
Q66 = Qmat[2, 2]

# -------------------------------------------------------
# 2) Thermal expansion alpha6 = -Lc_inv*(A1*alpha1 + A2*alpha2)
# -------------------------------------------------------
Lc_inv = np.linalg.inv(Lc)
alpha6 = -Lc_inv @ (A1 @ alpha1 + A2 @ alpha2)

alpha_11 = alpha6[0]
alpha_33 = alpha6[2]
# alpha_13 = alpha6[5]  # expected ~0, not used


# -------------------------------------------------------
# 3) CLT rotation: Qbar and alpha_bar for each ply
# -------------------------------------------------------
def Qbar_orthotropic(Q11, Q22, Q12, Q66, theta_deg):
    th = np.deg2rad(theta_deg)
    m = np.cos(th)
    n = np.sin(th)

    Q11b = Q11*m**4 + 2*(Q12+2*Q66)*m**2*n**2 + Q22*n**4
    Q22b = Q11*n**4 + 2*(Q12+2*Q66)*m**2*n**2 + Q22*m**4
    Q12b = (Q11+Q22-4*Q66)*m**2*n**2 + Q12*(m**4 + n**4)
    Q16b = (Q11-Q12-2*Q66)*m**3*n - (Q22-Q12-2*Q66)*m*n**3
    Q26b = (Q11-Q12-2*Q66)*m*n**3 - (Q22-Q12-2*Q66)*m**3*n
    Q66b = (Q11+Q22-2*Q12-2*Q66)*m**2*n**2 + Q66*(m**4 + n**4)

    return np.array([
        [Q11b, Q12b, Q16b],
        [Q12b, Q22b, Q26b],
        [Q16b, Q26b, Q66b],
    ], dtype=float)

def alpha_bar_2D(alpha1_inplane, alpha2_inplane, theta_deg):
    th = np.deg2rad(theta_deg)
    m = np.cos(th)
    n = np.sin(th)
    ax = alpha1_inplane*m**2 + alpha2_inplane*n**2
    ay = alpha1_inplane*n**2 + alpha2_inplane*m**2
    axy = 2*m*n*(alpha2_inplane - alpha1_inplane)
    return np.array([ax, ay, axy], dtype=float)


# -------------------------------------------------------
# 4) Build ABD + thermal resultants N*, M*
# -------------------------------------------------------
Qbar_list = []
eps_star_list = []
z = np.zeros(Nply + 1)
z[0] = -h / 2.0
for k in range(1, Nply + 1):
    z[k] = z[k-1] + t_ply

A = np.zeros((3, 3))
B = np.zeros((3, 3))
D = np.zeros((3, 3))
Nstar = np.zeros(3)
Mstar = np.zeros(3)

for k, th in enumerate(stack_angles_deg, start=1):
    Qb = Qbar_orthotropic(Q11, Q22, Q12, Q66, th)
    Qbar_list.append(Qb)
    dz = z[k] - z[k-1]
    dz2 = z[k]**2 - z[k-1]**2
    dz3 = z[k]**3 - z[k-1]**3

    A += Qb * dz
    B += 0.5 * Qb * dz2
    D += (1.0/3.0) * Qb * dz3

    ab = alpha_bar_2D(alpha_11, alpha_33, th)
    eps_star = ab * dT
    eps_star_list.append(ab * dT)
    Nstar += (Qb @ eps_star) * dz
    Mstar += 0.5 * (Qb @ eps_star) * dz2

ABD = np.block([[A, B],
                [B, D]])
load = np.hstack([Nstar, Mstar])  # [N*; M*]


# -------------------------------------------------------
# 5) Coupled CLPT-Rayleigh–Ritz with u0,v0,w
#    BC enforced by construction:
#      w has xi^2 eta^2  -> w=0 and dw/dx=0 at x=0; w=0 and dw/dy=0 at y=0
#      u0 has xi factor  -> u0=0 at x=0
#      v0 has eta factor -> v0=0 at y=0
# -------------------------------------------------------
def gauss_legendre(n):
    pts, wts = np.polynomial.legendre.leggauss(n)
    xi = 0.5 * (pts + 1.0)    # map [-1,1] -> [0,1]
    wi = 0.5 * wts
    return xi, wi

def build_basis_indices(p):
    return [(m, n) for m in range(p+1) for n in range(p+1)]

def ritz_solve(p=3, ngauss=10):
    idx = build_basis_indices(p)
    nb = len(idx)
    ndof = 3 * nb

    K = np.zeros((ndof, ndof))
    f = np.zeros(ndof)

    gpts, gwts = gauss_legendre(ngauss)

    for i, xi in enumerate(gpts):
        for j, eta in enumerate(gpts):
            wq = gwts[i] * gwts[j]
            wt = wq * (L * L)  # Jacobian for dA = L^2 dxi deta

            G = np.zeros((6, ndof))

            # u0 basis: u0 = sum p_mn * xi^m eta^n
            for a, (m, n) in enumerate(idx):
                du_dxi = 0.0 if m == 0 else m * (xi**(m-1)) * (eta**n)
                du_deta = 0.0 if n == 0 else n * (xi**m) * (eta**(n-1))

                u_x = (1.0 / L) * du_dxi
                u_y = (1.0 / L) * du_deta

                col = a
                G[0, col] = u_x
                G[2, col] = u_y

            # v0 basis: v0 = sum q_mn * xi^m eta^n
            for a, (m, n) in enumerate(idx):
                dv_dxi = 0.0 if m == 0 else m * (xi**(m-1)) * (eta**n)
                dv_deta = 0.0 if n == 0 else n * (xi**m) * (eta**(n-1))

                v_x = (1.0 / L) * dv_dxi
                v_y = (1.0 / L) * dv_deta

                col = nb + a
                G[1, col] = v_y
                G[2, col] = v_x

            # w basis: w = xi^2 eta^2 * sum a_mn xi^m eta^n = sum a_mn xi^(m+2) eta^(n+2)
            for a, (m, n) in enumerate(idx):
                px = m + 2
                py = n + 2

                d2w_dxi2 = px * (px - 1) * (xi**(px - 2)) * (eta**py)
                d2w_deta2 = py * (py - 1) * (xi**px) * (eta**(py - 2))
                d2w_dxideta = px * py * (xi**(px - 1)) * (eta**(py - 1))

                w_xx = (1.0 / (L * L)) * d2w_dxi2
                w_yy = (1.0 / (L * L)) * d2w_deta2
                w_xy = (1.0 / (L * L)) * d2w_dxideta

                col = 2 * nb + a
                G[3, col] = w_xx
                G[4, col] = w_yy
                G[5, col] = 2.0 * w_xy

            K += (G.T @ ABD @ G) * wt
            f += (G.T @ load) * wt

    # Regularize lightly for robustness
    reg = 1e-14 * np.trace(K) / K.shape[0]
    c = np.linalg.solve(K + reg * np.eye(K.shape[0]), f)
    return c, idx, nb

def eval_w_on_grid(coeffs, idx, nb, x, y):
    """
    Evaluate w(x,y) using the solved coefficients.
    w(x,y) = xi^2 eta^2 * sum a_mn * xi^m eta^n
    coeffs contains [u_coeffs(nb), v_coeffs(nb), w_coeffs(nb)]
    """
    xi = x / L
    eta = y / L
    a = coeffs[2*nb:3*nb]
    s = 0.0
    for k, (m, n) in enumerate(idx):
        s += a[k] * (xi**m) * (eta**n)
    return (xi**2) * (eta**2) * s
    
def eval_eps0_kappa(coeffs, idx, nb, x, y):
    xi = x / L
    eta = y / L

    p = coeffs[0:nb]         # u0 coeffs
    q = coeffs[nb:2*nb]      # v0 coeffs
    a = coeffs[2*nb:3*nb]    # w coeffs

    # u0 = sum p_mn * xi^m eta^n
    du_dxi = 0.0
    du_deta = 0.0
    for k, (m, n) in enumerate(idx):
        if m > 0:
            du_dxi += p[k] * m * (xi**(m-1)) * (eta**n)
        if n > 0:
            du_deta += p[k] * n * (xi**m) * (eta**(n-1))
    u_x = (1.0 / L) * du_dxi
    u_y = (1.0 / L) * du_deta

    # v0 = sum q_mn * xi^m eta^n
    dv_dxi = 0.0
    dv_deta = 0.0
    for k, (m, n) in enumerate(idx):
        if m > 0:
            dv_dxi += q[k] * m * (xi**(m-1)) * (eta**n)
        if n > 0:
            dv_deta += q[k] * n * (xi**m) * (eta**(n-1))
    v_x = (1.0 / L) * dv_dxi
    v_y = (1.0 / L) * dv_deta

    eps0 = np.array([u_x, v_y, u_y + v_x], dtype=float)

    # w = sum a_mn * xi^(m+2) eta^(n+2)
    d2w_dxi2 = 0.0
    d2w_deta2 = 0.0
    d2w_dxideta = 0.0
    for k, (m, n) in enumerate(idx):
        px = m + 2
        py = n + 2
        d2w_dxi2 += a[k] * px * (px - 1) * (xi**(px - 2)) * (eta**py)
        d2w_deta2 += a[k] * py * (py - 1) * (xi**px) * (eta**(py - 2))
        d2w_dxideta += a[k] * px * py * (xi**(px - 1)) * (eta**(py - 1))

    kx  = (1.0 / (L * L)) * d2w_dxi2
    ky  = (1.0 / (L * L)) * d2w_deta2
    kxy = (2.0 / (L * L)) * d2w_dxideta  # note factor 2
    kappa = np.array([kx, ky, kxy], dtype=float)

    return eps0, kappa


def ply_stress_global_xy(coeffs, idx, nb, x, y, z_eval, ply_id):
    """
    Stress in global plate axes at (x,y,z_eval) inside ply ply_id:
      sigma = Qbar * (eps0 + z*kappa - eps_star_ply)
    returns [sigma_x, sigma_y, tau_xy]
    """
    eps0, kappa = eval_eps0_kappa(coeffs, idx, nb, x, y)
    eps = eps0 + z_eval * kappa
    sig = Qbar_list[ply_id] @ (eps - eps_star_list[ply_id])
    return sig


def eval_resultants_NM(coeffs, idx, nb, x, y):
    """
    Resultant membrane forces and bending moments (per unit width):
      N = A*eps0 + B*kappa - N*
      M = B*eps0 + D*kappa - M*
    Returns N (N/m) and M (N)
    """
    eps0, kappa = eval_eps0_kappa(coeffs, idx, nb, x, y)
    N = A @ eps0 + B @ kappa - Nstar
    M = B @ eps0 + D @ kappa - Mstar
    return N, M


# -------------------------------------------------------
# 6) Run, then sample displacements on free edges
#    Free edges are x=L and y=L.
#    Take 10 equally spaced points INCLUDING endpoints:
#      - For x=L edge: (x=L, y=linspace(0,L,10)) includes (L,0) and (L,L)
#      - For y=L edge: (x=linspace(0,L,10), y=L) includes (0,L) and (L,L)
# -------------------------------------------------------
if __name__ == "__main__":
    for p_order in [3, 4, 5, 6, 7, 8, 9, 10, 11]:
        coeffs, idx, nb = ritz_solve(p=p_order, ngauss=12)

        # Corner (free corner) w(L,L)
        w_LL = eval_w_on_grid(coeffs, idx, nb, L, L)
        print(f"p={p_order}, w(L,L)={w_LL*1e3:.3f} mm")

    npts = 10
    ys = np.linspace(0.0, L, npts)
    xs = np.linspace(0.0, L, npts)

    print("Free edge x = L: 10 points (including y=0 fixed-end, y=L free corner)")
    print("   #    x(m)      y(m)        w(m)          w(mm)")
    for i, y in enumerate(ys, start=1):
        wv = eval_w_on_grid(coeffs, idx, nb, L, y)
        print(f"{i:4d}  {L:8.5f}  {y:8.5f}  {wv: .6e}  {wv*1e3: .3f}")

    print("\nFree edge y = L: 10 points (including x=0 fixed-end, x=L free corner)")
    print("   #    x(m)      y(m)        w(m)          w(mm)")
    for i, x in enumerate(xs, start=1):
        wv = eval_w_on_grid(coeffs, idx, nb, x, L)
        print(f"{i:4d}  {x:8.5f}  {L:8.5f}  {wv: .6e}  {wv*1e3: .3f}")
        
# =========================================================
    # Stresses through thickness at free corner + top/bottom "forces"
    # =========================================================
    x0, y0 = L, L

    print("\n==============================")
    print("Through-thickness stresses at free corner (x=L,y=L)")
    print("Note: stresses are generally DISCONTINUOUS across ply interfaces,")
    print("      so we print both sides at each interface z=z_k.")
    print("==============================")

    # z array already: z[0]..z[Nply], with z[0]=-h/2, z[Nply]=+h/2
    # Interface k is z=z[k]
    for k_int in range(Nply + 1):
        z_int = z[k_int]

        if k_int == 0:
            # bottom surface belongs to ply 1 (ply_id=0)
            sig = ply_stress_global_xy(coeffs, idx, nb, x0, y0, z_int, ply_id=0)
            print(f"\nInterface k={k_int:2d}  z={z_int:+.6e} m  (BOTTOM surface, ply 1 side)")
            print(f"  sigma_x = {sig[0]/1e6:+.3f} MPa,  sigma_y = {sig[1]/1e6:+.3f} MPa,  tau_xy = {sig[2]/1e6:+.3f} MPa")

        elif k_int == Nply:
            # top surface belongs to ply N (ply_id=Nply-1)
            sig = ply_stress_global_xy(coeffs, idx, nb, x0, y0, z_int, ply_id=Nply-1)
            print(f"\nInterface k={k_int:2d}  z={z_int:+.6e} m  (TOP surface, ply {Nply} side)")
            print(f"  sigma_x = {sig[0]/1e6:+.3f} MPa,  sigma_y = {sig[1]/1e6:+.3f} MPa,  tau_xy = {sig[2]/1e6:+.3f} MPa")

        else:
            # internal interface: between ply k_int (below) and ply k_int+1 (above)
            # below side = ply_id = k_int-1 (its top at z_int)
            # above side = ply_id = k_int (its bottom at z_int)
            sig_below = ply_stress_global_xy(coeffs, idx, nb, x0, y0, z_int, ply_id=k_int-1)
            sig_above = ply_stress_global_xy(coeffs, idx, nb, x0, y0, z_int, ply_id=k_int)

            print(f"\nInterface k={k_int:2d}  z={z_int:+.6e} m  (between ply {k_int} and ply {k_int+1})")
            print(f"  below (ply {k_int} side): sigma_x={sig_below[0]/1e6:+.3f} MPa, sigma_y={sig_below[1]/1e6:+.3f} MPa, tau_xy={sig_below[2]/1e6:+.3f} MPa")
            print(f"  above (ply {k_int+1} side): sigma_x={sig_above[0]/1e6:+.3f} MPa, sigma_y={sig_above[1]/1e6:+.3f} MPa, tau_xy={sig_above[2]/1e6:+.3f} MPa")

    # -------- top/bottom surface stresses (already included above, but summarize) ------
    sig_bot = ply_stress_global_xy(coeffs, idx, nb, x0, y0, z[0], ply_id=0)
    sig_top = ply_stress_global_xy(coeffs, idx, nb, x0, y0, z[-1], ply_id=Nply-1)

    print("\n==============================")
    print("Top/Bottom surface stresses at free corner (summary)")
    print("==============================")
    print(f"Bottom surface z={z[0]:+.6e} m (ply 1 side):   sigma_x={sig_bot[0]/1e6:+.3f} MPa, sigma_y={sig_bot[1]/1e6:+.3f} MPa")
    print(f"Top    surface z={z[-1]:+.6e} m (ply {Nply} side): sigma_x={sig_top[0]/1e6:+.3f} MPa, sigma_y={sig_top[1]/1e6:+.3f} MPa")

    # -------- "forces" on top/bottom: use resultants N and M (CLPT standard) --------
    N_res, M_res = eval_resultants_NM(coeffs, idx, nb, x0, y0)

    print("\n==============================")
    print("Resultant forces/moments at free corner (CLPT standard, per unit width)")
    print("N = [Nx, Ny, Nxy]  (N/m),   M = [Mx, My, Mxy] (N)")
    print("==============================")
    print(f"Nx  = {N_res[0]:+.6e} N/m,  Ny  = {N_res[1]:+.6e} N/m,  Nxy = {N_res[2]:+.6e} N/m")
    print(f"Mx  = {M_res[0]:+.6e} N,    My  = {M_res[1]:+.6e} N,    Mxy = {M_res[2]:+.6e} N")
    
    # -------- ply MID-SURFACE stresses at free corner --------
    print("\n==============================")
    print("Ply mid-surface stresses at free corner (x=L,y=L)")
    print("z_mid(k) = (z[k-1]+z[k]) / 2, stress taken inside ply k")
    print("==============================")
    print(" ply  angle(deg)      z_mid(m)        sigma_x(MPa)   sigma_y(MPa)   tau_xy(MPa)")
    for ply_id, ang in enumerate(stack_angles_deg):
        z_mid_k = 0.5 * (z[ply_id] + z[ply_id + 1])  # z0..zNply
        sig_mid = ply_stress_global_xy(coeffs, idx, nb, x0, y0, z_mid_k, ply_id)
        print(f"{ply_id+1:4d}  {ang:9.1f}  {z_mid_k:+.6e}  {sig_mid[0]/1e6:+12.3f}  {sig_mid[1]/1e6:+12.3f}  {sig_mid[2]/1e6:+12.3f}")
