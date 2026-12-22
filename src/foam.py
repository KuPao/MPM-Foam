import taichi as ti
import numpy as np
write_to_disk = True
write_particle_log = False  # dump every particle to {frame}.txt (slow)
# Try to run on GPU. Use arch=ti.opengl on old GPUs
ti.init(arch=ti.gpu)
dim = 3
quality = 1  # Use a larger value for higher-res simulations
n_side = 12 * quality  # particles along each edge of the cube
n_particles, n_grid = n_side ** dim, 84 * quality
dx, inv_dx = 1 / n_grid, float(n_grid)
dt = 1e-4 / quality
frame_dt = 2e-3
n_frames = 400
particle_spacing = 0.01 / quality

"""foam var"""
# Table I of the paper, converted to SI units (kappa and mu are listed in kPa
# there, yield_stress in Pa).
#   density [kg/m^3], kappa: bulk modulus [Pa], mu: shear modulus [Pa],
#   yield_stress: sigma_Y [Pa], eta: viscosity [Pa s^h],
#   h: Herschel-Bulkley power (< 1 shear thinning, > 1 shear thickening),
#   tear_stress: sigma_T, eta_p: plasticity relaxation coefficient [s]
materials = {
    'shaving_cream': dict(density=77.7, kappa=109.0e3, mu=0.29e3,
                          yield_stress=31.9, eta=27.2, h=0.22,
                          tear_stress=217.5, eta_p=0.35),
    'oobleck': dict(density=1000.0, kappa=109.0e3, mu=11.2e3,
                    yield_stress=0.1, eta=10.0, h=2.8,
                    tear_stress=1.0, eta_p=0.3),
}
material = materials['shaving_cream']
density = material['density']
kappa = material['kappa']
mu = material['mu']
yield_stress = material['yield_stress']
eta = material['eta']
h = material['h']
tear_stress = material['tear_stress']
eta_p = material['eta_p']
gravity = -10.0
flip_ratio = 0.95
enable_tearing = True
sticky_walls = True  # foam adheres to the walls; False lets it slide freely
"""foam var"""

# Nodes with index <= wall_lo or >= wall_hi are inside the domain walls
wall_lo, wall_hi = 2, n_grid - 3

"""particle attribute"""
x = ti.Vector.field(dim, dtype=ti.f32, shape=n_particles)  # position
v = ti.Vector.field(dim, dtype=ti.f32, shape=n_particles)  # velocity
# total deformation gradient (elastic and plastic)
F = ti.Matrix.field(dim, dim, dtype=ti.f32, shape=n_particles)
# volume preserving elastic left Cauchy-Green tensor, det(b) = 1. Between
# Update_Limit_Deformation_Gradient and Plastic_Flow it holds the prediction.
b_e = ti.Matrix.field(dim, dim, dtype=ti.f32, shape=n_particles)
p_m = ti.field(dtype=ti.f32, shape=n_particles)
rho = ti.field(dtype=ti.f32, shape=n_particles)  # initial density
vol = ti.field(dtype=ti.f32, shape=n_particles)  # initial volume
weak = ti.field(dtype=ti.i32, shape=n_particles)
"""particle attribute"""

"""grid attribute"""
grid_v = ti.Vector.field(dim, dtype=ti.f32, shape=(n_grid, n_grid, n_grid))
new_grid_v = ti.Vector.field(dim, dtype=ti.f32, shape=(n_grid, n_grid, n_grid))
grid_f = ti.Vector.field(dim, dtype=ti.f32, shape=(n_grid, n_grid, n_grid))
grid_m = ti.field(dtype=ti.f32, shape=(n_grid, n_grid, n_grid))
"""grid attribute"""

""" particle palette """
ti_palette = ti.field(dtype=ti.i64, shape=256)
ti_palette_index = ti.field(dtype=ti.i64, shape=n_particles)
""" particle palette """


@ti.func
def N(x: float):
    abs_x = ti.abs(x)
    result = 0.0
    if abs_x < 1:
        result = 0.5 * abs_x**3 - abs_x**2 + 2 / 3
    elif abs_x < 2:
        result = -1 / 6 * abs_x**3 + abs_x**2 - 2 * abs_x + 4 / 3
    return result


@ti.func
def N_grad(x: float):
    abs_x = ti.abs(x)
    result = 0.0
    if abs_x < 1:
        result = 1.5 * abs_x**2 - 2 * abs_x
    elif abs_x < 2:
        result = -0.5 * abs_x**2 + 2 * abs_x - 2
    return result * ti.math.sign(x)


@ti.func
def stencil(p):
    """
    First node of the 4x4x4 stencil that a cubic B-spline covers, and N / N'
    for each (node, axis)
    """
    xg = p * inv_dx
    base = ti.floor(xg).cast(int) - 1
    w = ti.Matrix.zero(ti.f32, 4, 3)
    dw = ti.Matrix.zero(ti.f32, 4, 3)
    for n in ti.static(range(4)):
        for d in ti.static(range(3)):
            diff = xg[d] - (base[d] + n)
            w[n, d] = N(diff)
            dw[n, d] = N_grad(diff)
    return base, w, dw


@ti.func
def wip(w, i, j, k):
    return w[i, 0] * w[j, 1] * w[k, 2]


@ti.func
def wip_grad(w, dw, i, j, k):
    return inv_dx * ti.Vector([
        dw[i, 0] * w[j, 1] * w[k, 2],
        w[i, 0] * dw[j, 1] * w[k, 2],
        w[i, 0] * w[j, 1] * dw[k, 2]
    ])


@ti.func
def dev(A):
    return A - (A.trace() / 3) * ti.Matrix.identity(ti.f32, 3)


@ti.func
def diag_matrix(v):
    return ti.Matrix([
        [v[0], 0.0, 0.0],
        [0.0, v[1], 0.0],
        [0.0, 0.0, v[2]]
    ])


@ti.func
def eig3x3(A):
    """
    Eigenvalues and eigenvectors (columns) of a symmetric matrix by cyclic
    Jacobi rotations. Unlike closed form solutions it stays accurate for
    (nearly) repeated eigenvalues, which is the common case here.
    """
    D = A
    V = ti.Matrix.identity(ti.f32, 3)
    for _ in range(6):
        for p, q in ti.static(((0, 1), (0, 2), (1, 2))):
            if D[p, q] != 0:
                theta = 0.5 * (D[q, q] - D[p, p]) / D[p, q]
                t = 1 / (ti.abs(theta) + ti.sqrt(theta**2 + 1))
                if theta < 0:
                    t = -t
                c = 1 / ti.sqrt(t**2 + 1)
                s = t * c
                R = ti.Matrix.identity(ti.f32, 3)
                R[p, p] = c
                R[q, q] = c
                R[p, q] = s
                R[q, p] = -s
                D = R.transpose() @ D @ R
                D[p, q] = 0
                D[q, p] = 0
                V = V @ R
    return ti.Vector([D[0, 0], D[1, 1], D[2, 2]]), V


@ti.func
def plastic_cauchy_green(p):
    """ C^p = F^T (b^e)^-1 F, with the volume change removed """
    return F[p].determinant()**(-2 / 3) * \
        F[p].transpose() @ b_e[p].inverse() @ F[p]


@ti.kernel
def P2G():
    for I in ti.grouped(grid_m):
        grid_v[I] = ti.Vector.zero(ti.f32, dim)
        grid_m[I] = 0

    for p in x:
        base, w, dw = stencil(x[p])
        for i, j, k in ti.ndrange(4, 4, 4):
            index = base + ti.Vector([i, j, k])
            weight = wip(w, i, j, k)
            grid_v[index] += weight * p_m[p] * v[p]
            grid_m[index] += weight * p_m[p]

    for I in ti.grouped(grid_m):
        if grid_m[I] > 0:
            grid_v[I] /= grid_m[I]


@ti.kernel
def Compute_Particle_Volumes_and_Densities():
    for p in x:
        base, w, dw = stencil(x[p])
        mass = 0.0
        for i, j, k in ti.ndrange(4, 4, 4):
            mass += wip(w, i, j, k) * grid_m[base + ti.Vector([i, j, k])]
        rho[p] = mass / dx**3
        vol[p] = p_m[p] / rho[p]


@ti.kernel
def Detect_Tearing_Part():
    for p in x:
        weak[p] = int(dev(plastic_cauchy_green(p)).norm() > tear_stress)


@ti.kernel
def Grid_Force():
    for I in ti.grouped(grid_f):
        grid_f[I] = ti.Vector.zero(ti.f32, dim)

    for p in x:
        J = F[p].determinant()
        stress = (1 / J) * (kappa / 2 * (J**2 - 1) *
                            ti.Matrix.identity(ti.f32, 3) + mu * dev(b_e[p]))
        if weak[p] == 1:
            # Torn foam resists compression only
            eigvals, eigvecs = eig3x3(stress)
            stress = eigvecs @ diag_matrix(ti.min(eigvals, 0.0)) @ \
                eigvecs.transpose()

        base, w, dw = stencil(x[p])
        for i, j, k in ti.ndrange(4, 4, 4):
            index = base + ti.Vector([i, j, k])
            grid_f[index] -= vol[p] * J * stress @ wip_grad(w, dw, i, j, k)


@ti.func
def collide(vel, d, in_lo, in_hi):
    """ Velocity after contact with the walls perpendicular to axis d """
    result = vel
    if in_lo or in_hi:
        if ti.static(sticky_walls):
            result = ti.Vector.zero(ti.f32, dim)
        elif in_lo:
            result[d] = ti.max(vel[d], 0.0)
        else:
            result[d] = ti.min(vel[d], 0.0)
    return result


@ti.kernel
def Update_Grid_V():
    for I in ti.grouped(grid_m):
        new_grid_v[I] = ti.Vector.zero(ti.f32, dim)
        if grid_m[I] > 0:
            new_v = grid_v[I] + dt * grid_f[I] / grid_m[I]
            new_v[1] += dt * gravity
            for d in ti.static(range(dim)):  # Boundary conditions
                new_v = collide(new_v, d, I[d] <= wall_lo, I[d] >= wall_hi)
            new_grid_v[I] = new_v


@ti.kernel
def Update_Limit_Deformation_Gradient():
    for p in x:
        base, w, dw = stencil(x[p])
        v_g = ti.Matrix.zero(ti.f32, 3, 3)
        for i, j, k in ti.ndrange(4, 4, 4):
            index = base + ti.Vector([i, j, k])
            v_g += new_grid_v[index].outer_product(wip_grad(w, dw, i, j, k))

        f = ti.Matrix.identity(ti.f32, 3) + dt * v_g
        J_f = f.determinant()
        f_normal = J_f**(-1 / 3) * f
        b_pre = f_normal @ b_e[p] @ f_normal.transpose()

        if weak[p] == 1:
            eigvals, eigvecs = eig3x3(b_e[p])
            eigvals_pre, eigvecs_pre = eig3x3(b_pre)
            if eigvals_pre.max() > eigvals.max():
                # Shear is accumulating, only retain the rotation
                U, sig, V = ti.svd(f_normal)
                f_normal = U @ V.transpose()
                b_pre = f_normal @ b_e[p] @ f_normal.transpose()
                f = J_f**(1 / 3) * f_normal
            if F[p].determinant() > 1 and J_f > 1:
                f = f_normal  # Discard further expansion

        F[p] = f @ F[p]
        b_e[p] = b_pre


@ti.kernel
def Update_Particle_V():
    for p in x:
        base, w, dw = stencil(x[p])
        v_PIC = ti.Vector.zero(ti.f32, dim)
        v_FLIP = v[p]
        for i, j, k in ti.ndrange(4, 4, 4):
            index = base + ti.Vector([i, j, k])
            weight = wip(w, i, j, k)
            v_PIC += weight * new_grid_v[index]
            v_FLIP += weight * (new_grid_v[index] - grid_v[index])
        v[p] = (1 - flip_ratio) * v_PIC + flip_ratio * v_FLIP


@ti.func
def return_mapping(norm_s_pre, y_s, mu_prime):
    """ Solve the Herschel-Bulkley flow for |s| in [y_s, norm_s_pre] """
    norm_s = 0.0
    if ti.static(eta == 0 or h == 1):
        norm_s = norm_s_pre - \
            (norm_s_pre - y_s) / (1 + eta / (2 * mu_prime * dt))
    else:
        s_min, s_max = y_s, norm_s_pre
        for _ in range(30):  # enough to exhaust f32 precision
            norm_s = (s_min + s_max) / 2
            g = eta**(1 / h) * (norm_s - norm_s_pre) + \
                2 * mu_prime * dt * (norm_s - y_s)**(1 / h)
            if g < 0:
                s_min = norm_s
            else:
                s_max = norm_s
    return norm_s


@ti.kernel
def Plastic_Flow():
    for p in x:
        tr = b_e[p].trace()
        s_pre = mu * dev(b_e[p])
        norm_s_pre = s_pre.norm()
        y_s = ti.sqrt(2 / 3) * yield_stress
        if norm_s_pre > y_s:
            norm_s = return_mapping(norm_s_pre, y_s, tr / 3 * mu)
            b = (norm_s / norm_s_pre / mu) * s_pre + \
                (tr / 3) * ti.Matrix.identity(ti.f32, 3)
            b_e[p] = b.determinant()**(-1 / 3) * b


@ti.kernel
def Plastic_Recovery():
    for p in x:
        eigvals, eigvecs = eig3x3(plastic_cauchy_green(p))
        R = diag_matrix(eigvals**((ti.exp(-dt / eta_p) - 1) / 2))
        F[p] = F[p] @ eigvecs @ R @ eigvecs.transpose()


@ti.kernel
def Particle_Collision():
    for p in x:
        for d in ti.static(range(dim)):
            v[p] = collide(v[p], d, x[p][d] <= wall_lo * dx,
                           x[p][d] >= wall_hi * dx)


@ti.kernel
def Particle_Position():
    for p in x:
        x[p] = x[p] + dt*v[p]


def substep():
    P2G()
    if enable_tearing:
        Detect_Tearing_Part()
    Grid_Force()
    Update_Grid_V()
    Update_Limit_Deformation_Gradient()
    Update_Particle_V()
    Plastic_Flow()
    Plastic_Recovery()
    Particle_Collision()
    Particle_Position()


def particle_log(path, np_x, v, F, color):
    with open(path, 'w') as f:
        for p in range(n_particles):
            f.write('particle '+str(p)+'\n')
            f.write('x:\n')
            f.write(str(np_x[p][0])+" "+str(np_x[p][1])+" "+str(np_x[p][2])+"\n")
            f.write('color:\n')
            f.write(f'{color[p]:06x}\n')
            f.write('v:\n')
            f.write(str(v[p][0])+" "+str(v[p][1])+" "+str(v[p][2])+"\n")
            if (abs(v[p][1]) < 0.001):
                f.write('small v\n')
            f.write('F:\n')
            for i in range(3):
                f.write(str(F[p][i, 0])+" "+str(F[p][i, 1]) +
                        " "+str(F[p][i, 2])+"\n")


@ti.kernel
def initialize():
    base = ti.Vector([0.5, 0.6, 0.5])
    for i, j, k in ti.ndrange(n_side, n_side, n_side):
        index = i * n_side * n_side + j * n_side + k
        x[index] = base + particle_spacing * ti.Vector([i, j, k])
        v[index] = ti.Vector.zero(ti.f32, dim)
        F[index] = ti.Matrix.identity(ti.f32, dim)
        b_e[index] = ti.Matrix.identity(ti.f32, dim)
        p_m[index] = density * particle_spacing**3
        weak[index] = 0
    for i in range(84):
        progress = i / 83
        r = int(256 * (1 - progress) * 0.8)
        g = int(206 * (1 - progress) + 50)
        b = int(206 * (1 - progress) + 50)
        ti_palette[i] = ((r << 16) | (g << 8) | b)


@ti.kernel
def compute_palette_indices():
    for p in x:
        depth = x[p][2]  # 取 Z 值
        depth_min = 0.0  # 可以预先计算
        depth_max = 1.0  # 可以预先计算
        depth_normalized = (depth - depth_min) / (depth_max - depth_min)
        ti_palette_index[p] = ti_palette[ti.cast(
            depth_normalized * 84, ti.i32)]


def setup():
    initialize()
    P2G()
    Compute_Particle_Volumes_and_Densities()


def main():
    setup()
    gui = ti.GUI("MPM-Foam", res=int(1024 * 0.8), background_color=0x000000)

    for frame in range(n_frames):
        np_x = x.to_numpy()
        if not np.isfinite(np_x).all() or not np.isfinite(F.to_numpy()).all():
            raise RuntimeError(f"simulation diverged before frame {frame}")

        angle_x = 0.5
        angle_y = 0.3

        # project to 2D screen space, scaled to keep the whole domain visible
        scale = 1 / (1 + max(angle_x, angle_y))
        screen_x = scale * (np_x[:, 0] + (1 - np_x[:, 2]) * angle_x)
        screen_y = scale * (np_x[:, 1] + (1 - np_x[:, 2]) * angle_y)

        # Adjust radius based on depth
        depth = np_x[:, 2].copy()
        depth_min, depth_max = depth.min(), depth.max()
        depth_range = max(depth_max - depth_min, 1e-6)  # 避免除以零
        depth_normalized = (depth - depth_min) / depth_range

        size_min, size_max = 1.0, 2.5
        radii = size_min + depth_normalized * (size_max - size_min)

        compute_palette_indices()
        colors = ti_palette_index.to_numpy()
        # Draw Particles
        screen_pos = np.stack([screen_x, screen_y], axis=-1)
        gui.circles(screen_pos, radius=radii, color=colors)
        if write_particle_log:
            particle_log(f'{frame:06d}.txt', np_x, v.to_numpy(),
                         F.to_numpy(), colors)
        # Change to gui.show() to stop writing images to disk
        gui.show(f'{frame:06d}.png' if write_to_disk else None)

        for s in range(round(frame_dt / dt)):
            substep()


if __name__ == '__main__':
    main()
