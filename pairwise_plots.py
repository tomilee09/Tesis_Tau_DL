import numpy as np
import awkward as ak
import matplotlib.pyplot as plt

# Estilo sencillo y legible (sin CMS/ATLAS ni mplhep)
_BASE_RC = {
    "figure.dpi": 140,
    "savefig.dpi": 200,
    "font.size": 13,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
}


def aplicar_estilo_simple() -> None:
    """Aplica un estilo limpio con Matplotlib vanilla."""
    plt.rcParams.update(_BASE_RC)


# Mapeo de etiquetas a versiones en LaTeX
LATEX_LABELS = {
    "HToBB": r"$H\to b\bar{b}$",
    "HToCC": r"$H\to c\bar{c}$",
    "HToGG": r"$H\to \gamma\gamma$",
    "HToWW2Q1L": r"$H\to WW\to 2q\,1\ell\,\nu$",
    "HToWW4Q": r"$H\to WW\to 4q$",
    "TTBar": r"$t\bar{t}$ (had.)",
    "TTBarLep": r"$t\bar{t}$ (lep.)",
    "WToQQ": r"$W\to q\bar{q}$",
    "ZToQQ": r"$Z\to q\bar{q}$",
    "ZJetsToNuNu": r"$Z\to \nu\bar{\nu}$ + jets",
}


def label_bonito(nombre):
    """Devuelve el nombre de proceso en LaTeX si está en el diccionario."""
    return LATEX_LABELS.get(str(nombre), str(nombre))


def delta_phi(phi1, phi2):
    d = phi1 - phi2
    return (d + np.pi) % (2 * np.pi) - np.pi


def to_numpy_padded(arr, max_particles):
    """Pad/clip y rellena None con 0; devuelve NumPy (denso)."""
    a = ak.Array(arr)
    if ak.ndim(a) == 0:
        a = ak.Array([a])
    try:
        a = ak.pad_none(a, max_particles, axis=0, clip=True)
    except Exception:
        # Fallback si la profundidad no permite axis=0 (caso ya-jagged)
        a = ak.pad_none(a, max_particles, axis=1, clip=True)
    a = ak.fill_none(a, 0)
    return ak.to_numpy(a)


def pairwise_vars_from_jet(jet, max_particles=64, eps=1e-8):
    """
    Calcula variables pairwise para un solo jet.

    Campos esperados en el record: part_px, part_py, part_pz, part_energy.
    Retorna un dict con arrays 1D (solo off-diagonal y partículas válidas):
      dR, log_kT, z, log_m2
    """
    px = to_numpy_padded(jet["part_px"], max_particles)
    py = to_numpy_padded(jet["part_py"], max_particles)
    pz = to_numpy_padded(jet["part_pz"], max_particles)
    E = to_numpy_padded(jet["part_energy"], max_particles)

    pt = np.sqrt(np.maximum(px * px + py * py, eps))
    phi = np.arctan2(py, px)
    eta = 0.5 * np.log(np.maximum(E + pz, eps) / np.maximum(E - pz, eps))

    # Matrices NxN
    eta_i = eta[:, None]
    eta_j = eta[None, :]
    phi_i = phi[:, None]
    phi_j = phi[None, :]
    dphi = delta_phi(phi_i, phi_j)
    deta = eta_j - eta_i
    dR = np.sqrt(np.maximum(deta * deta + dphi * dphi, eps))

    pt_i = pt[:, None]
    pt_j = pt[None, :]
    kT = np.minimum(pt_i, pt_j) * dR
    z = np.minimum(pt_i, pt_j) / (pt_i + pt_j + eps)

    E_i = E[:, None]
    E_j = E[None, :]
    px_i = px[:, None]
    px_j = px[None, :]
    py_i = py[:, None]
    py_j = py[None, :]
    pz_i = pz[:, None]
    pz_j = pz[None, :]
    E_sum = E_i + E_j
    px_sum = px_i + px_j
    py_sum = py_i + py_j
    pz_sum = pz_i + pz_j
    m2 = E_sum * E_sum - (px_sum * px_sum + py_sum * py_sum + pz_sum * pz_sum)
    m2 = np.maximum(m2, eps)

    # Off-diagonal y solo partículas con pt>0
    N = len(pt)
    mask_valid = pt > 0
    mask_mat = mask_valid[:, None] & mask_valid[None, :]
    offdiag = ~np.eye(N, dtype=bool)
    keep = mask_mat & offdiag

    out = {
        "dR": dR[keep],
        "log_kT": np.log(np.maximum(kT[keep], eps)),
        "z": z[keep],
        "log_m2": np.log(np.maximum(m2[keep], eps)),
    }
    return out


def recolectar_pairwise(
    ak_array,
    label_field="origin",
    label_value=None,
    n_jets=2000,
    max_particles=64,
    seed=42,
):
    """
    Recolecta variables pairwise de varios jets (opcionalmente filtrando por clase).
    """
    rng = np.random.default_rng(seed)

    if label_value is not None:
        ak_sel = ak_array[ak_array[label_field] == label_value]
    else:
        ak_sel = ak_array

    n = len(ak_sel)
    n_use = min(n_jets, n)
    idx = rng.choice(n, size=n_use, replace=False) if n_use < n else np.arange(n)
    ak_sub = ak_sel[idx]

    acum = {"dR": [], "log_kT": [], "z": [], "log_m2": []}
    for jet in ak_sub:
        pv = pairwise_vars_from_jet(jet, max_particles=max_particles)
        for k in acum:
            acum[k].append(pv[k])

    for k in acum:
        acum[k] = np.concatenate(acum[k], axis=0) if len(acum[k]) else np.array([])
    return acum


def plot_pairwise_hists(pairwise_dicts, labels, outpath=None, bins=60):
    """
    Histograms de dR/log_kT/z/log_m2. `labels` ya debería venir con LaTeX.
    """
    aplicar_estilo_simple()

    variables = [
        ("dR", r"$\Delta R_{ij}$"),
        ("log_kT", r"$\log(k_T)$"),
        ("z", r"$z$"),
        ("log_m2", r"$\log(m_{ij}^2)$"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.ravel()

    for ax, (key, title) in zip(axes, variables):
        for d, lab in zip(pairwise_dicts, labels):
            x = d.get(key, np.array([]))
            if x.size == 0:
                continue
            lo, hi = np.quantile(x, [0.01, 0.99])
            x_plot = x[(x >= lo) & (x <= hi)]
            ax.hist(
                x_plot,
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2,
                label=lab,
            )

        ax.set_title(title)
        ax.set_ylabel("densidad")
        ax.legend(loc="best")

    fig.tight_layout()
    if outpath:
        fig.savefig(outpath)
    plt.show()


# Aplica el estilo limpio por defecto al importar
aplicar_estilo_simple()
