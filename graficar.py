# # -*- coding: utf-8 -*-
# """
# HEP plotting tools con:
# - Estilo CMS (si hay mplhep) y fix de superposición con el título
# - Selección por PDG/carga (jagged) + selección por-jet (sample/decay)
# - Histogramas por partícula, por jet (count/sum/mean) y por decaimiento
# - Helpers para bucles por variable

# Requisitos: numpy, awkward, matplotlib (opcional: mplhep, seaborn)
# """

# from __future__ import annotations
# import math
# import warnings
# from contextlib import contextmanager

# import numpy as np
# import awkward as ak
# import matplotlib
# import matplotlib.pyplot as plt

# # (opcional) seaborn para una grilla suave
# try:
#     import seaborn as sns
#     _HAVE_SEABORN = True
# except Exception:
#     _HAVE_SEABORN = False

# # Estilos opcionales ATLAS / CMS
# _HAVE_ATLAS = False
# try:
#     import atlas_mpl_style as ampl
#     _HAVE_ATLAS = True
# except Exception:
#     _HAVE_ATLAS = False

# _HAVE_MPLHEP = False
# try:
#     import mplhep as hep
#     _HAVE_MPLHEP = True
# except Exception:
#     _HAVE_MPLHEP = False


# # =========================================================
# # Estilo global
# # =========================================================
# def set_plot_style(font_size: int = 15, use_tex: bool = False) -> None:
#     plt.rcParams.update(plt.rcParamsDefault)
#     plt.rcParams["figure.dpi"] = 120
#     plt.rcParams["savefig.dpi"] = 300
#     plt.rcParams["font.size"] = font_size
#     plt.rcParams["axes.titlesize"] = font_size + 1
#     plt.rcParams["axes.labelsize"] = font_size
#     plt.rcParams["xtick.labelsize"] = font_size - 1
#     plt.rcParams["ytick.labelsize"] = font_size - 1
#     plt.rcParams["legend.fontsize"] = max(font_size - 1, 10)
#     plt.rcParams["text.usetex"] = bool(use_tex)
#     plt.rcParams["font.family"] = "serif" if use_tex else "DejaVu Sans"
#     if _HAVE_SEABORN:
#         sns.set_theme(style="whitegrid", context="talk")


# # ---------- Tau decay modes (0..15) ----------
# # Nota: 0,1,2,10,11 son los HPS “estándar”.
# # Incluimos 3,4,12,13,14 y usamos etiquetas genéricas para 5–9 y 15 (rare/other),
# # para tener cobertura completa 0..15 sin romper en datasets extendidos.
# TAU_DM_ID2NAME = {
#      0: "OneProng0PiZero",
#      1: "OneProng1PiZero",
#      2: "OneProng2PiZero",
#      3: "OneProng3PiZero",
#      4: "OneProng4PiZero",
#      5: "OneProngNPiZero",
#      6: "Other6",
#      7: "Other7",
#      8: "Other8",
#      9: "Other9",
#     10: "ThreeProng0PiZero",
#     11: "ThreeProng1PiZero",
#     12: "ThreeProng2PiZero",
#     13: "ThreeProng3PiZero",
#     14: "ThreeProngNPiZero",
#     15: "RareDecayMode",
# }
# TAU_DM_NAME2ID = {v: k for k, v in TAU_DM_ID2NAME.items()}

# DECAY_LATEX = {
#     "OneProng0PiZero":   r"1\text{-prong},\,0\pi^{0}",
#     "OneProng1PiZero":   r"1\text{-prong},\,1\pi^{0}",
#     "OneProng2PiZero":   r"1\text{-prong},\,2\pi^{0}",
#     "OneProng3PiZero":   r"1\text{-prong},\,3\pi^{0}",
#     "OneProng4PiZero":   r"1\text{-prong},\,4\pi^{0}",
#     "OneProngNPiZero":   r"1\text{-prong},\,N\pi^{0}",
#     "ThreeProng0PiZero": r"3\text{-prong},\,0\pi^{0}",
#     "ThreeProng1PiZero": r"3\text{-prong},\,1\pi^{0}",
#     "ThreeProng2PiZero": r"3\text{-prong},\,2\pi^{0}",
#     "ThreeProng3PiZero": r"3\text{-prong},\,3\pi^{0}",
#     "ThreeProngNPiZero": r"3\text{-prong},\,N\pi^{0}",
#     "Other6":            r"\text{other-6}",
#     "Other7":            r"\text{other-7}",
#     "Other8":            r"\text{other-8}",
#     "Other9":            r"\text{other-9}",
#     "RareDecayMode":     r"\text{rare}",
# }

# def decay_id_to_name(dm_id) -> str:
#     try:
#         i = int(dm_id)
#         return TAU_DM_ID2NAME.get(i, f"DM{i}")
#     except Exception:
#         return str(dm_id)

# def decay_id_to_latex(dm_id) -> str:
#     name = decay_id_to_name(dm_id)
#     return DECAY_LATEX.get(name, rf"\texttt{{{name}}}")


# @contextmanager
# def aplicar_estilo_cms(usar: bool = False):
#     """Aplica estilo CMS vía mplhep si está disponible; sino, cae a un estilo limpio."""
#     rc_backup = plt.rcParams.copy()
#     try:
#         if usar and _HAVE_MPLHEP:
#             hep.style.use("CMS")
#         else:
#             set_plot_style()
#         yield
#     finally:
#         plt.rcParams.update(rc_backup)


# def decorador_cms(func):
#     def _wrap(*args, **kwargs):
#         usar = bool(kwargs.pop("estilo_cms", kwargs.pop("cms", False)))
#         with aplicar_estilo_cms(usar):
#             return func(*args, **kwargs)
#     return _wrap


# def _energy_text(sqrt_s_label: str | None, lumi_label: str | None) -> str:
#     parts = []
#     if sqrt_s_label: parts.append(sqrt_s_label)
#     if lumi_label:   parts.append(lumi_label)
#     return " • ".join(parts)


# def annotate_experiment(ax: plt.Axes,
#                         experiment: str = "CMS",
#                         status: str = "Preliminary",
#                         sqrt_s_label: str | None = r"$\sqrt{s}=13.6\,\mathrm{TeV}$",
#                         lumi_label: str | None = None) -> None:
#     """Etiqueta CMS sin chocar con el título (dentro del eje, arriba-izquierda)."""
#     energy_line = _energy_text(sqrt_s_label, lumi_label)

#     if _HAVE_MPLHEP and experiment.upper() == "CMS":
#         hep.cms.label(llabel=status, ax=ax, data=False, com=None, lumi=None, loc=0)
#         if energy_line:
#             ax.text(0.01, 0.94, energy_line, transform=ax.transAxes,
#                     ha="left", va="top", fontsize=plt.rcParams["axes.labelsize"])
#         return

#     if _HAVE_ATLAS and experiment.upper() == "ATLAS":
#         ampl.draw_atlas_label(x=0.01, y=1.02, status="wip", simulation=True, ax=ax, desc=status)
#         if energy_line:
#             ax.text(0.01, 0.96, energy_line, transform=ax.transAxes,
#                     ha="left", va="top", fontsize=plt.rcParams["axes.labelsize"])
#     else:
#         ax.text(0.01, 1.02, f"{experiment} • {status}", transform=ax.transAxes,
#                 ha="left", va="top", fontsize=plt.rcParams["axes.titlesize"], weight="bold")
#         if energy_line:
#             ax.text(0.01, 0.96, energy_line, transform=ax.transAxes,
#                     ha="left", va="top", fontsize=plt.rcParams["axes.labelsize"])


# def watermark(ax: plt.Axes,
#               text: str = "analysis in progress",
#               alpha: float = 0.12,
#               fontsize: int | None = None) -> None:
#     fs = fontsize or (plt.rcParams["axes.titlesize"] + 6)
#     ax.text(0.5, 0.5, text.upper(), transform=ax.transAxes,
#             ha="center", va="center", fontsize=fs, alpha=alpha,
#             rotation=30, color="gray")


# def save_figure(fig: plt.Figure,
#                 path_base: str,
#                 formats: tuple[str, ...] = ("png", "pdf"),
#                 tight: bool = True) -> None:
#     # Evitar mezclar constrained_layout con tight_layout
#     if tight and not getattr(fig, "get_constrained_layout", lambda: False)():
#         fig.tight_layout()
#     for ext in formats:
#         fig.savefig(f"{path_base}.{ext}", bbox_inches="tight")


# # =========================================================
# # Helpers Awkward y detección de campos
# # =========================================================
# def _ak_to_numpy_1d(arr) -> np.ndarray:
#     if isinstance(arr, (ak.Array, ak.highlevel.Array)):
#         try:
#             flat = ak.flatten(arr, axis=None)
#         except Exception:
#             flat = arr
#         out = ak.to_numpy(flat)
#     else:
#         out = np.asarray(arr)
#     out = out[np.isfinite(out)]
#     return out


# def _ordered_unique_labels(ak_array, label_field: str) -> np.ndarray:
#     labs = ak.to_numpy(ak_array[label_field])
#     uniq, first_idx = np.unique(labs, return_index=True)
#     return uniq[np.argsort(first_idx)]


# def _lista_campos(ak_array):
#     try:
#         return list(ak.fields(ak_array))
#     except Exception:
#         return []


# def _detect_field(ak_array, candidatos: list[str]) -> str | None:
#     campos = set(_lista_campos(ak_array))
#     for c in candidatos:
#         if c in campos:
#             return c
#     return None


# def _is_jagged(arr) -> bool:
#     try:
#         return "var" in str(ak.type(arr)).lower()
#     except Exception:
#         return False


# def _try_cast_int(arr):
#     try:
#         arr_int = ak.values_astype(arr, np.int64)
#         return True, arr_int
#     except Exception:
#         return False, None


# # =========================================================
# # PDG
# # =========================================================
# PDG_MAP = {
#     "electron": 11, "positron": -11,
#     "muon": 13, "antimuon": -13,
#     "tau_minus": 15, "tau_plus": -15,
#     "photon": 22, "gamma": 22, "gluon": 21,
#     "pi_plus": 211, "pi_minus": -211, "pi0": 111,
#     "pion_plus": 211, "pion_minus": -211,
#     "K_plus": 321, "K_minus": -321, "K_long": 130, "K_short": 310,
#     "proton": 2212, "antiproton": -2212, "neutron": 2112, "antineutron": -2112,
#     "W_plus": 24, "W_minus": -24, "Z0": 23, "Higgs": 25,
# }
# INV_PDG_MAP = {v: k for k, v in PDG_MAP.items()}

# PDG_LATEX = {
#     "electron": r"e^{-}", "positron": r"e^{+}",
#     "muon": r"\mu^{-}",   "antimuon": r"\mu^{+}",
#     "tau_minus": r"\tau^{-}", "tau_plus": r"\tau^{+}",
#     "photon": r"\gamma", "gamma": r"\gamma", "gluon": r"g",
#     "pi_plus": r"\pi^{+}", "pi_minus": r"\pi^{-}", "pi0": r"\pi^{0}",
#     "pion_plus": r"\pi^{+}", "pion_minus": r"\pi^{-}",
#     "K_plus": r"K^{+}", "K_minus": r"K^{-}",
#     "K_long": r"K^{0}_{L}", "K_short": r"K^{0}_{S}",
#     "proton": r"p", "antiproton": r"\bar{p}",
#     "neutron": r"n", "antineutron": r"\bar{n}",
#     "W_plus": r"W^{+}", "W_minus": r"W^{-}",
#     "Z0": r"Z^{0}", "Higgs": r"H",
# }

# def _pdg_item_to_latex(item):
#     if isinstance(item, str):
#         if item in PDG_LATEX:
#             return PDG_LATEX[item]
#         if item in PDG_MAP and PDG_MAP[item] in INV_PDG_MAP:
#             return PDG_LATEX.get(INV_PDG_MAP[PDG_MAP[item]], rf"\mathrm{{{item}}}")
#         try:
#             code = int(item)
#             name = INV_PDG_MAP.get(code, None)
#             return PDG_LATEX.get(name, rf"{code}")
#         except Exception:
#             return rf"\mathrm{{{item}}}"
#     try:
#         code = int(item)
#         name = INV_PDG_MAP.get(code, None)
#         return PDG_LATEX.get(name, rf"{code}")
#     except Exception:
#         return rf"\mathrm{{{item}}}"


# PDG_CANDIDATOS = [
#     "reco_cand_pdg", "reco_cand_pdgid", "reco_cand_pdg_id",
#     "part_pdg", "part_pdgid", "part_pdgId", "part_pid",
#     "pdg", "pdgid", "pdgId", "pid"
# ]
# CHARGE_CANDIDATOS = [
#     "reco_cand_charge", "part_charge", "charge", "q", "reco_cand_q"
# ]


# def _isin_jagged(arr, allowed_values):
#     allowed_values = list(allowed_values) if allowed_values is not None else []
#     if len(allowed_values) == 0:
#         return (arr != arr)
#     mask = (arr == allowed_values[0])
#     for v in allowed_values[1:]:
#         mask = mask | (arr == v)
#     return mask


# def _to_list(x):
#     if x is None:
#         return None
#     if isinstance(x, (list, tuple, set, np.ndarray)):
#         return list(x)
#     return [x]


# # =========================================================
# # Masks de selección
# # =========================================================
# def _build_particle_mask(
#     ak_array,
#     *,
#     pdg_in=None,
#     charge_in=None,
#     field_filters=None,
#     pdg_field: str | None = None,
#     charge_field: str | None = None,
# ):
#     masks = []

#     if pdg_field is None and pdg_in is not None:
#         pdg_field = _detect_field(ak_array, PDG_CANDIDATOS)
#         if pdg_field is None:
#             campos = ", ".join(_lista_campos(ak_array))
#             raise ValueError(
#                 "Se pidió filtrar por PDG pero no se detectó campo PDG. "
#                 "Pasa explícitamente pdg_field='part_pdgId' (u otro válido). "
#                 f"Campos: [{campos}]"
#             )

#     if charge_field is None and charge_in is not None:
#         charge_field = _detect_field(ak_array, CHARGE_CANDIDATOS)
#         if charge_field is None:
#             campos = ", ".join(_lista_campos(ak_array))
#             raise ValueError(
#                 "Se pidió filtrar por carga pero no se detectó campo de carga. "
#                 "Pasa charge_field='part_charge' (u otro válido). "
#                 f"Campos: [{campos}]"
#             )

#     if pdg_in is not None:
#         pdg_in = _to_list(pdg_in)
#         codes = []
#         for item in pdg_in:
#             if isinstance(item, str) and item in PDG_MAP:
#                 codes.append(PDG_MAP[item])
#             else:
#                 try:
#                     codes.append(int(item))
#                 except Exception:
#                     codes.append(item)
#         pdg_arr = ak_array[pdg_field]
#         try:
#             pdg_arr_cmp = ak.values_astype(pdg_arr, np.int64)
#             codes_cmp = np.array([int(x) for x in codes], dtype=np.int64)
#         except Exception:
#             pdg_arr_cmp = ak.values_astype(pdg_arr, np.str_)
#             codes_cmp = np.array([str(x) for x in codes], dtype=object)
#         mask_pdg = _isin_jagged(pdg_arr_cmp, codes_cmp)
#         masks.append(mask_pdg)

#     if charge_in is not None:
#         charge_in = [int(v) for v in _to_list(charge_in)]
#         ch_arr = ak.values_astype(ak_array[charge_field], np.int64)
#         mask_ch = _isin_jagged(ch_arr, np.array(charge_in, dtype=np.int64))
#         masks.append(mask_ch)

#     if field_filters:
#         for field, allowed in field_filters.items():
#             if field not in _lista_campos(ak_array):
#                 warnings.warn(f"[field_filters] El campo '{field}' no existe. Se ignora.")
#                 continue
#             arr = ak_array[field]
#             if callable(allowed):
#                 mask_tmp = allowed(arr)
#             elif isinstance(allowed, tuple) and len(allowed) == 2 and allowed[0] in (">", ">=", "<", "<=", "==", "!="):
#                 op, thr = allowed
#                 if op == ">":   mask_tmp = arr > thr
#                 elif op == ">=": mask_tmp = arr >= thr
#                 elif op == "<":  mask_tmp = arr < thr
#                 elif op == "<=": mask_tmp = arr <= thr
#                 elif op == "==": mask_tmp = arr == thr
#                 else:            mask_tmp = arr != thr
#             else:
#                 allowed_list = _to_list(allowed)
#                 mask_tmp = _isin_jagged(arr, np.array(allowed_list, dtype=object))
#             masks.append(mask_tmp)

#     if not masks:
#         return None
#     mask = masks[0]
#     for m in masks[1:]:
#         mask = mask & m
#     return mask


# def _map_decay_vals_to_ints(valores):
#     ints = []
#     it = (list(valores) if not isinstance(valores, (list,tuple,set,np.ndarray)) else valores)
#     for v in it:
#         if isinstance(v, (int, np.integer)):
#             ints.append(int(v))
#         else:
#             s = str(v)
#             if s in TAU_DM_NAME2ID:
#                 ints.append(int(TAU_DM_NAME2ID[s]))
#             else:
#                 try:
#                     ints.append(int(s))
#                 except Exception:
#                     pass
#     return ints


# def _build_jet_mask(
#     ak_array,
#     *,
#     sample_in=None,
#     decay_in=None,
#     sample_field=None,
#     decay_field=None,
# ):
#     """
#     Devuelve máscara 1D por-jet combinando (AND):
#       - sample_field ∈ sample_in  [OR dentro]
#       - decay_field  ∈ decay_in   [OR dentro]
#     Soporta columnas escalares o jagged.
#     """
#     campos = set(_lista_campos(ak_array))
#     masks = []

#     if sample_in is not None and sample_field is None:
#         for cand in ["df_name", "sample", "dataset", "file"]:
#             if cand in campos:
#                 sample_field = cand
#                 break

#     if decay_in is not None and decay_field is None:
#         for cand in ["gen_jet_tau_decaymode", "tau_decaymode", "tau_decayMode"]:
#             if cand in campos:
#                 decay_field = cand
#                 break

#     def _mask_in_scalar_strings(arr_1d, valores):
#         arr_np = ak.to_numpy(arr_1d)
#         return np.isin(arr_np.astype(str), [str(v) for v in valores])

#     def _mask_in(field, valores):
#         if field is None or valores is None or field not in campos:
#             return None
#         arr = ak_array[field]

#         # sample (normalmente string, escalar)
#         if field == sample_field:
#             if _is_jagged(arr):
#                 arr_f = ak.fill_none(arr, [])
#                 counts = ak.to_numpy(ak.num(arr_f, axis=1))
#                 flat   = ak.to_numpy(ak.flatten(arr_f))
#                 flat_s = np.asarray(flat).astype(str)
#                 arr_s  = ak.Array(ak.unflatten(flat_s, counts))
#                 m = None
#                 it = (valores if isinstance(valores, (list,tuple,set,np.ndarray)) else [valores])
#                 for v in it:
#                     comp = (arr_s == str(v))
#                     m = comp if m is None else (m | comp)
#                 m1d = ak.fill_none(ak.any(m, axis=1), False)
#                 return ak.to_numpy(m1d)
#             else:
#                 return _mask_in_scalar_strings(arr, valores)

#         # decay (puede ser int o string, escalar o jagged)
#         if field == decay_field:
#             is_num, arr_int = _try_cast_int(arr)
#             if is_num:
#                 allowed_ints = _map_decay_vals_to_ints(valores)
#                 if _is_jagged(arr_int):
#                     m = None
#                     for v in allowed_ints:
#                         comp = (arr_int == v)
#                         m = comp if m is None else (m | comp)
#                     m1d = ak.fill_none(ak.any(m, axis=1), False)
#                     return ak.to_numpy(m1d)
#                 else:
#                     return np.isin(ak.to_numpy(arr_int), np.array(allowed_ints, dtype=np.int64))
#             else:
#                 if _is_jagged(arr):
#                     arr_f = ak.fill_none(arr, [])
#                     counts = ak.to_numpy(ak.num(arr_f, axis=1))
#                     flat   = ak.to_numpy(ak.flatten(arr_f))
#                     flat_s = np.asarray(flat).astype(str)
#                     arr_s  = ak.Array(ak.unflatten(flat_s, counts))
#                     m = None
#                     it = (valores if isinstance(valores, (list,tuple,set,np.ndarray)) else [valores])
#                     for v in it:
#                         comp = (arr_s == str(v))
#                         m = comp if m is None else (m | comp)
#                     m1d = ak.fill_none(ak.any(m, axis=1), False)
#                     return ak.to_numpy(m1d)
#                 else:
#                     return _mask_in_scalar_strings(arr, valores)

#         # genérico
#         if _is_jagged(arr):
#             is_num2, arr_int2 = _try_cast_int(arr)
#             if is_num2:
#                 allowed = []
#                 it = (valores if isinstance(valores, (list,tuple,set,np.ndarray)) else [valores])
#                 for v in it:
#                     try:
#                         allowed.append(int(v))
#                     except Exception:
#                         pass
#                 m = None
#                 for v in allowed:
#                     comp = (arr_int2 == v)
#                     m = comp if m is None else (m | comp)
#                 m1d = ak.fill_none(ak.any(m, axis=1), False)
#                 return ak.to_numpy(m1d)
#             arr_f = ak.fill_none(arr, [])
#             counts = ak.to_numpy(ak.num(arr_f, axis=1))
#             flat   = ak.to_numpy(ak.flatten(arr_f))
#             flat_s = np.asarray(flat).astype(str)
#             arr_s  = ak.Array(ak.unflatten(flat_s, counts))
#             m = None
#             it = (valores if isinstance(valores, (list,tuple,set,np.ndarray)) else [valores])
#             for v in it:
#                 comp = (arr_s == str(v))
#                 m = comp if m is None else (m | comp)
#             m1d = ak.fill_none(ak.any(m, axis=1), False)
#             return ak.to_numpy(m1d)
#         else:
#             is_num3, arr_int3 = _try_cast_int(arr)
#             if is_num3:
#                 allowed = []
#                 it = (valores if isinstance(valores, (list,tuple,set,np.ndarray)) else [valores])
#                 for v in it:
#                     try:
#                         allowed.append(int(v))
#                     except Exception:
#                         pass
#                 return np.isin(ak.to_numpy(arr_int3), np.array(allowed, dtype=np.int64))
#             return _mask_in_scalar_strings(arr, valores)

#     m_sample = _mask_in(sample_field, sample_in)
#     m_decay  = _mask_in(decay_field,  decay_in)

#     for m in (m_sample, m_decay):
#         if m is not None:
#             masks.append(m)

#     if not masks:
#         return None
#     m = masks[0]
#     for mm in masks[1:]:
#         m = (m & mm)
#     return m


# # =========================================================
# # Hist general (Awkward escalar o jagged)
# # =========================================================
# @decorador_cms
# def hist(ak_array,
#          column: str,
#          label_field: str = "origin",
#          bins: int | np.ndarray = 50,
#          alpha: float = 0.9,
#          density: bool = True,
#          value_range: tuple[float, float] | None = None,
#          mode: str = "overlay",     # "overlay" | "grouped" | "subplots"
#          figsize=(7, 5.5),
#          flow: str = "sum",         # "none" | "sum" (si mplhep)
#          logx: bool = False,
#          logy: bool = False,
#          experiment: str = "CMS",
#          sqrt_s_label: str | None = r"$\sqrt{s}=13.6\,\mathrm{TeV}$",
#          lumi_label: str | None = None,
#          add_watermark: bool = False,
#          title: str | None = None,
#          weights_field: str | None = None,
#          save_as: str | None = None) -> None:

#     set_plot_style()

#     if label_field not in _lista_campos(ak_array):
#         for cand in ["origin", "label", "y", "process", "class"]:
#             if cand in _lista_campos(ak_array):
#                 label_field = cand
#                 break

#     labels = _ordered_unique_labels(ak_array, label_field)

#     # Edges globales
#     if isinstance(bins, int):
#         all_vals = _ak_to_numpy_1d(ak_array[column])
#         if value_range is not None:
#             vmin, vmax = value_range
#             edges = np.linspace(vmin, vmax, bins + 1)
#         else:
#             edges = np.histogram_bin_edges(all_vals, bins=bins)
#     else:
#         edges = np.asarray(bins)

#     def get_vals_and_w(label):
#         mask = (ak_array[label_field] == label)
#         arr = ak_array[column][mask]
#         vals = _ak_to_numpy_1d(arr)
#         if value_range is not None:
#             vmin, vmax = value_range
#             vals = vals[(vals >= vmin) & (vals <= vmax)]
#         if weights_field and (weights_field in _lista_campos(ak_array)):
#             w = _ak_to_numpy_1d(ak_array[weights_field][mask])
#             w = w[: len(vals)] if len(w) != len(vals) else w
#         else:
#             w = None
#         return vals, w

#     if mode == "overlay":
#         fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
#         for lab in labels:
#             vals, w = get_vals_and_w(lab)
#             if _HAVE_MPLHEP:
#                 h, e = np.histogram(vals, bins=edges, weights=w, density=density)
#                 hep.histplot(h, bins=e, ax=ax, histtype="step", lw=1.0, flow=flow, label=str(lab))
#             else:
#                 ax.hist(vals, bins=edges, weights=w, density=density, histtype="step", lw=1.0, label=str(lab), alpha=alpha)
#         ax.legend(frameon=True)

#     elif mode == "grouped":
#         fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
#         centers = (edges[:-1] + edges[1:]) / 2
#         width = (edges[1] - edges[0]) / (len(labels) + 1)
#         for i, lab in enumerate(labels):
#             vals, w = get_vals_and_w(lab)
#             cts, _ = np.histogram(vals, bins=edges, weights=w, density=density)
#             offs = centers - (len(labels) * width) / 2 + i * width + width / 2
#             ax.bar(offs, cts, width=width, alpha=alpha, label=str(lab))
#         ax.legend(frameon=True)

#     elif mode == "subplots":
#         fig, axs = plt.subplots(1, len(labels), figsize=(4 * len(labels), figsize[1]), sharey=True, constrained_layout=True)
#         if len(labels) == 1:
#             axs = [axs]
#         for a, lab in zip(axs, labels):
#             vals, w = get_vals_and_w(lab)
#             if _HAVE_MPLHEP:
#                 h, e = np.histogram(vals, bins=edges, weights=w, density=density)
#                 hep.histplot(h, bins=e, ax=a, histtype="step", lw=1.0, flow=flow, label=str(lab))
#             else:
#                 a.hist(vals, bins=edges, weights=w, density=density, histtype="step", lw=1.0, label=str(lab), alpha=alpha)
#             a.set_title(str(lab))
#             a.grid(True, alpha=0.3)
#         ax = axs[0]
#     else:
#         raise ValueError("mode debe ser 'overlay', 'grouped' o 'subplots'")

#     if logx: ax.set_xscale("log")
#     if logy: ax.set_yscale("log")

#     ax.set_xlabel(column)
#     ax.set_ylabel("Density" if density else "Count")
#     ax.set_title(title or f"Distribution of {column}", loc="center", pad=8)

#     annotate_experiment(ax, experiment=experiment, status="Preliminary",
#                         sqrt_s_label=sqrt_s_label, lumi_label=lumi_label)
#     if add_watermark:
#         watermark(ax)

#     if save_as:
#         save_figure(fig, save_as)
#     plt.show()


# # =========================================================
# # Conteo/suma/promedio por jet, con selección por partícula
# # =========================================================
# @decorador_cms
# def plot_particle_counts_per_jet(
#     ak_array,
#     part_field: str | None = None,
#     label_field: str = "origin",
#     *,
#     bins=50,
#     alpha=0.9,
#     density=False,
#     mode="overlay",                      # "overlay" | "grouped" | "subplots"
#     plot_range=None,
#     label_names=None,
#     count_mode="count",                  # "count" | "sum" | "mean"
#     pdg_in=None,
#     charge_in=None,
#     field_filters=None,
#     pdg_field: str | None = None,
#     charge_field: str | None = None,
#     # filtros por-jet
#     sample_in=None,
#     sample_field: str | None = None,
#     decay_in=None,
#     decay_field: str | None = None,
#     figsize=(7, 5.5),
#     flow: str = "sum",
#     logx: bool = False,
#     logy: bool = False,
#     experiment: str = "CMS",
#     sqrt_s_label: str | None = r"$\sqrt{s}=13.6\,\mathrm{TeV}$",
#     lumi_label: str | None = None,
#     add_watermark: bool = False,
#     title: str | None = None,
#     save_as: str | None = None,
#     mostrar_seleccion: bool = True,
#     seleccion_loc: str = "upper right",
# ):
#     """Hist por-jet: número, suma o promedio de una variable de partículas por jet."""
#     set_plot_style()

#     if label_field not in _lista_campos(ak_array):
#         for cand in ["origin", "label", "y", "process", "class"]:
#             if cand in _lista_campos(ak_array):
#                 label_field = cand
#                 break

#     jets_global_mask = _build_jet_mask(
#         ak_array,
#         sample_in=sample_in,
#         decay_in=decay_in,
#         sample_field=sample_field,
#         decay_field=decay_field,
#     )

#     labs_np = ak.to_numpy(ak_array[label_field])
#     unique_vals, first_idx = np.unique(labs_np, return_index=True)
#     labels = unique_vals[np.argsort(first_idx)]

#     if label_names is None:
#         name_of = {lab: str(lab) for lab in labels}
#     elif isinstance(label_names, dict):
#         name_of = {lab: label_names.get(lab, str(lab)) for lab in labels}
#     else:
#         if len(label_names) != len(labels):
#             raise ValueError("label_names debe coincidir en largo con labels.")
#         name_of = {lab: label_names[i] for i, lab in enumerate(labels)}

#     mask_particles = _build_particle_mask(
#         ak_array,
#         pdg_in=pdg_in,
#         charge_in=charge_in,
#         field_filters=field_filters,
#         pdg_field=pdg_field,
#         charge_field=charge_field,
#     )

#     def _buscar_campo_jagged_base():
#         candidatos = []
#         for c in ["part_charge", "part_pt", "part_px", "part_py", "part_pz",
#                   "reco_cand_charge", "reco_cand_pdg", "reco_cand_pt"]:
#             if c in _lista_campos(ak_array):
#                 candidatos.append(c)
#         for f in _lista_campos(ak_array):
#             try:
#                 t = ak.type(ak_array[f])
#                 if "var" in str(t).lower():
#                     candidatos.append(f)
#             except Exception:
#                 pass
#         return candidatos[0] if candidatos else None

#     def _values_per_jet_for_label(lab):
#         jets_mask = (ak_array[label_field] == lab)
#         if jets_global_mask is not None:
#             jets_mask = jets_mask & jets_global_mask

#         base_field = part_field if (part_field and part_field in _lista_campos(ak_array)) else _buscar_campo_jagged_base()
#         if base_field is None:
#             raise ValueError("No se encontró un campo jagged para dimensionar el conteo.")

#         if count_mode == "count":
#             if mask_particles is None:
#                 vals = ak.num(ak_array[base_field][jets_mask], axis=1)
#             else:
#                 vals = ak.sum(mask_particles[jets_mask], axis=1)
#             return ak.to_numpy(vals)

#         if part_field is None:
#             raise ValueError("Para 'sum' o 'mean' debes pasar 'part_field' numérico.")

#         arr = ak_array[part_field][jets_mask]
#         if mask_particles is None:
#             if count_mode == "sum":
#                 vals = ak.sum(arr, axis=1)
#             else:
#                 counts = ak.num(arr, axis=1)
#                 sums = ak.sum(arr, axis=1)
#                 vals = ak.where(counts > 0, sums / counts, 0)
#         else:
#             m = mask_particles[jets_mask]
#             sums = ak.sum(ak.where(m, arr, 0), axis=1)
#             if count_mode == "sum":
#                 vals = sums
#             else:
#                 counts = ak.sum(m, axis=1)
#                 vals = ak.where(counts > 0, sums / counts, 0)
#         return ak.to_numpy(vals)

#     counts_by_label = {lab: _values_per_jet_for_label(lab) for lab in labels}

#     if plot_range is not None:
#         vmin, vmax = plot_range
#         edges = np.linspace(vmin, vmax, int(bins) + 1)
#     else:
#         mins = [np.min(v) for v in counts_by_label.values() if v.size > 0]
#         maxs = [np.max(v) for v in counts_by_label.values() if v.size > 0]
#         if not mins:
#             print("No hay datos para graficar.")
#             return
#         vmin, vmax = float(np.min(mins)), float(np.max(maxs))
#         if vmin == vmax:
#             vmin -= 0.5; vmax += 0.5
#         edges = np.linspace(vmin, vmax, int(bins) + 1)

#     if mode == "overlay":
#         fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
#         for lab, vals in counts_by_label.items():
#             if _HAVE_MPLHEP:
#                 h, e = np.histogram(vals, bins=edges, density=density)
#                 hep.histplot(h, bins=e, ax=ax, histtype="step", lw=1.0, flow=flow, label=name_of[lab])
#             else:
#                 ax.hist(vals, bins=edges, alpha=alpha, density=density, label=name_of[lab], histtype="step", lw=1.0)
#         ax.legend(frameon=True)

#     elif mode == "grouped":
#         fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
#         centers = (edges[:-1] + edges[1:]) / 2
#         width   = (edges[1] - edges[0]) / (len(labels) + 1)
#         for i, lab in enumerate(labels):
#             cts, _ = np.histogram(counts_by_label[lab], bins=edges, density=density)
#             offs = centers - (len(labels)*width)/2 + i*width + width/2
#             ax.bar(offs, cts, width=width, alpha=alpha, label=name_of[lab])
#         ax.legend(frameon=True)

#     elif mode == "subplots":
#         fig, axs = plt.subplots(1, len(labels), figsize=(4*len(labels), figsize[1]), sharey=True, constrained_layout=True)
#         if len(labels) == 1:
#             axs = [axs]
#         for a, lab in zip(axs, labels):
#             vals = counts_by_label[lab]
#             if _HAVE_MPLHEP:
#                 h, e = np.histogram(vals, bins=edges, density=density)
#                 hep.histplot(h, bins=e, ax=a, histtype="step", lw=1.0, flow=flow)
#             else:
#                 a.hist(vals, bins=edges, alpha=alpha, density=density, histtype="step", lw=1.0)
#             a.set_title(name_of[lab])
#             a.grid(True, alpha=0.3)
#         ax = axs[0]
#     else:
#         raise ValueError("mode debe ser 'overlay', 'grouped' o 'subplots'")

#     if logx: ax.set_xscale("log")
#     if logy: ax.set_yscale("log")

#     base_x_label = {
#         "count": "Nº de partículas seleccionadas por jet",
#         "sum":   f"Suma de '{part_field}' sobre selección por jet",
#         "mean":  f"Promedio de '{part_field}' sobre selección por jet",
#     }[count_mode]
#     ax.set_xlabel(base_x_label)
#     ax.set_ylabel("Density" if density else "Count")
#     ax.set_title(title or "Distribución por jet (con selección por partícula)", loc="center", pad=8)

#     annotate_experiment(ax, experiment=experiment, status="Preliminary",
#                         sqrt_s_label=sqrt_s_label, lumi_label=lumi_label)
#     if add_watermark:
#         watermark(ax)

#     if mostrar_seleccion and (pdg_in or charge_in or field_filters or sample_in or decay_in):
#         lineas = []
#         if pdg_in:
#             items = [_pdg_item_to_latex(x) for x in (list(pdg_in) if not isinstance(pdg_in, (list, tuple, set, np.ndarray)) else pdg_in)]
#             lineas.append(r"$\mathrm{PDG}\in\{\," + r",\,".join(items) + r"\,\}$")
#         if charge_in:
#             it = (list(charge_in) if not isinstance(charge_in, (list, tuple, set, np.ndarray)) else charge_in)
#             chs = []
#             for q in it:
#                 s = f"{int(q)}"
#                 chs.append(s if s.startswith("-") else f"+{s}" if not s.startswith("+") else s)
#             lineas.append(r"$q\in\{\," + r",\,".join(chs) + r"\,\}$")
#         if sample_in:
#             sams = (list(sample_in) if not isinstance(sample_in, (list, tuple, set, np.ndarray)) else sample_in)
#             sams_tex = [rf"\texttt{{{str(s)}}}" for s in sams]
#             lineas.append(r"$\mathrm{sample}\in\{\," + r",\,".join(sams_tex) + r"\,\}$")
#         if decay_in:
#             decs = (list(decay_in) if not isinstance(decay_in, (list, tuple, set, np.ndarray)) else decay_in)
#             decs_tex = [decay_id_to_latex(d) if isinstance(d, (int,np.integer)) else DECAY_LATEX.get(str(d), rf"\texttt{{{str(d)}}}") for d in decs]
#             lineas.append(r"$\tau\text{-decay}\in\{\," + r",\,".join(decs_tex) + r"\,\}$")

#         texto = "\n".join(lineas)
#         if texto:
#             _poner_caja_seleccion(ax, texto, loc=seleccion_loc, fontsize=None, alpha=0.85)

#     if save_as:
#         save_figure(fig, save_as)
#     plt.show()


# def _poner_caja_seleccion(ax, texto, loc="upper right", fontsize=None, alpha=0.85):
#     if not texto:
#         return
#     x, y, ha, va = 0.98, 0.98, "right", "top"
#     if loc == "upper left":
#         x, y, ha, va = 0.02, 0.98, "left", "top"
#     elif loc == "lower right":
#         x, y, ha, va = 0.98, 0.02, "right", "bottom"
#     elif loc == "lower left":
#         x, y, ha, va = 0.02, 0.02, "left", "bottom"
#     fs = fontsize or max(plt.rcParams.get("legend.fontsize", 11) - 1, 9)
#     ax.text(
#         x, y, texto, transform=ax.transAxes, ha=ha, va=va,
#         fontsize=fs,
#         bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=alpha)
#     )


# # =========================================================
# # Hist por partícula agrupado por DECAY (jet->part)
# # =========================================================
# # def hist_particle_scalar_por_decay(
# #     ak_array,
# #     part_field: str,
# #     decay_field: str = "gen_jet_tau_decaymode",
# #     *,
# #     bins: int | np.ndarray = 50,
# #     density: bool = True,
# #     logy: bool = True,
# #     title: str | None = None,
# #     estilo_cms: bool = True,
# #     experiment: str = "CMS",
# #     sqrt_s_label: str | None = r"$\sqrt{s}=13.6\,\mathrm{TeV}$",
# #     lumi_label: str | None = None,
# #     save_as: str | None = None,
# # ):
# #     """
# #     Toma un campo jagged de partículas (part_field) y agrupa por el decay del jet que las contiene.
# #     Construye un ak.Array temporal con campos:
# #       - value: valores de la variable por partícula
# #       - label: nombre LaTeX del decaimiento
# #     y llama a hist(..., label_field='label')
# #     """
# #     if part_field not in _lista_campos(ak_array):
# #         raise ValueError(f"'{part_field}' no existe en el array.")
# #     if decay_field not in _lista_campos(ak_array):
# #         raise ValueError(f"'{decay_field}' no existe en el array.")

# #     arr = ak_array[part_field]                         # jagged [jet][particle]
# #     if not _is_jagged(arr):
# #         raise ValueError(f"'{part_field}' debe ser jagged por partícula.")

# #     # broadcast decay -> jagged
# #     decay_b, arr_b = ak.broadcast_arrays(ak_array[decay_field], arr)
# #     # flatten
# #     vals_flat = ak.to_numpy(ak.flatten(arr_b, axis=None))
# #     dec_flat  = ak.to_numpy(ak.flatten(decay_b, axis=None))
# #     # map a nombres LaTeX
# #     labels_flat = np.array([decay_id_to_latex(x) for x in dec_flat], dtype=object)
# #     # reconstruir jagged label con las mismas longitudes por jet
# #     counts = ak.to_numpy(ak.num(arr, axis=1))
# #     labels_jagged = ak.Array(ak.unflatten(labels_flat, counts))

# #     # paquete temporal
# #     tmp = ak.Array({
# #         "value": arr,
# #         "label": labels_jagged
# #     })

# #     # hist por partícula, agrupado por decay
# #     hist(tmp,
# #          column="value",
# #          label_field="label",
# #          bins=bins,
# #          density=density,
# #          logy=logy,
# #          title=title or f"{part_field} por partícula (agrupado por decay)",
# #          experiment=experiment,
# #          sqrt_s_label=sqrt_s_label,
# #          lumi_label=lumi_label,
# #          save_as=save_as,
# #          estilo_cms=estilo_cms)

# def hist_particle_scalar_por_decay(
#     ak_array,
#     part_field: str,
#     decay_field: str = "gen_jet_tau_decaymode",
#     *,
#     bins: int | np.ndarray = 50,
#     density: bool = True,
#     logy: bool = True,
#     title: str | None = None,
#     estilo_cms: bool = True,
#     experiment: str = "CMS",
#     sqrt_s_label: str | None = r"$\sqrt{s}=13.6\,\mathrm{TeV}$",
#     lumi_label: str | None = None,
#     save_as: str | None = None,
# ):
#     """
#     Hist por partícula del campo 'part_field', agrupado por el decaimiento del jet.
#     Implementación plana (1D) para evitar object-dtype y problemas de jagged labels.
#     """
#     # Validaciones básicas
#     if part_field not in _lista_campos(ak_array):
#         raise ValueError(f"'{part_field}' no existe en el array.")
#     if decay_field not in _lista_campos(ak_array):
#         raise ValueError(f"'{decay_field}' no existe en el array.")

#     arr = ak_array[part_field]  # jagged: [jet][particle]
#     if not _is_jagged(arr):
#         raise ValueError(f"'{part_field}' debe ser jagged por partícula.")

#     # Broadcast del decay del jet a cada partícula y aplanado 1D
#     decay_b, arr_b = ak.broadcast_arrays(ak_array[decay_field], arr)
#     vals_flat_ak = ak.flatten(arr_b, axis=None)      # Awkward 1D (numérico)
#     dec_flat_ak  = ak.flatten(decay_b, axis=None)    # Awkward 1D (int/str/None)

#     # Convertimos decays a rótulos LaTeX -> lista de strings (NO numpy object)
#     dec_flat_np = ak.to_numpy(dec_flat_ak)
#     labels_list = [decay_id_to_latex(x) for x in dec_flat_np]

#     # Construimos un "dataset" plano con value (numérico) y label (string)
#     tmp = ak.Array({
#         "value": ak.to_numpy(vals_flat_ak),  # float64 1D
#         "label": labels_list                 # strings 1D
#     })

#     # Usamos el hist genérico agrupando por 'label'
#     hist(tmp,
#          column="value",
#          label_field="label",
#          bins=bins,
#          density=density,
#          logy=logy,
#          title=title or f"{part_field} por partícula (agrupado por decaimiento)",
#          experiment=experiment,
#          sqrt_s_label=sqrt_s_label,
#          lumi_label=lumi_label,
#          save_as=save_as,
#          estilo_cms=estilo_cms)

# # =========================================================
# # Azúcar: variable escalar de jet
# # =========================================================
# def plot_jet_scalar(ak_array,
#                     field: str,
#                     label_field: str = "origin",
#                     **kwargs) -> None:
#     return hist(ak_array, column=field, label_field=label_field, **kwargs)


# # =========================================================
# # (Opcionales) Plots 2D/3D de partículas (sin cambios sustantivos)
# # =========================================================
# _shape_map = {
#     "photon":         "*",
#     "electron":       "^",
#     "muon":           "v",
#     "charged_hadron": "o",
#     "neutral_hadron": "s",
#     "other":          "x",
# }

# def _particle_type_labels(ak_array, jet_idx: int) -> np.ndarray:
#     def _get(name):
#         return ak.to_numpy(ak_array[name][jet_idx]) if name in _lista_campos(ak_array) else None

#     mask_ph = _get("part_isPhoton")
#     mask_el = _get("part_isElectron")
#     mask_mu = _get("part_isMuon")
#     mask_ch = _get("part_isChargedHadron")
#     mask_nh = _get("part_isNeutralHadron")

#     n = 0
#     for m in [mask_ph, mask_el, mask_mu, mask_ch, mask_nh]:
#         if m is not None:
#             n = len(m); break
#     if n == 0:
#         return np.array([], dtype=object)

#     tipos = np.full(n, "other", dtype=object)
#     if mask_ph is not None: tipos[mask_ph] = "photon"
#     if mask_el is not None: tipos[mask_el] = "electron"
#     if mask_mu is not None: tipos[mask_mu] = "muon"
#     if mask_ch is not None: tipos[mask_ch] = "charged_hadron"
#     if mask_nh is not None: tipos[mask_nh] = "neutral_hadron"
#     return tipos


# @decorador_cms
# def plot_jet_particles_2d(ak_array,
#                           jet_index: int,
#                           size: int = 40,
#                           alpha: float = 0.85,
#                           scale_quiver: float = 0.35,
#                           cmap_charge: str = "coolwarm",
#                           cmap_quiver: str = "viridis",
#                           figsize=(7, 6),
#                           experiment: str = "CMS",
#                           sqrt_s_label: str | None = r"$\sqrt{s}=13.6\,\mathrm{TeV}$",
#                           lumi_label: str | None = None,
#                           add_watermark: bool = False,
#                           title: str | None = None,
#                           save_as: str | None = None) -> None:
#     set_plot_style()

#     def _get(field):
#         return ak.to_numpy(ak_array[field][jet_index]) if field in _lista_campos(ak_array) else None

#     deta   = _get("part_deta"); dphi = _get("part_dphi")
#     px     = _get("part_px");   py   = _get("part_py");  pz = _get("part_pz")
#     charge = _get("part_charge")
#     if any(v is None for v in [deta, dphi, px, py, pz, charge]):
#         raise ValueError("Faltan campos requeridos para plot_jet_particles_2d (deta, dphi, px, py, pz, charge).")

#     tipos  = _particle_type_labels(ak_array, jet_index)

#     valid = np.isfinite(deta) & np.isfinite(dphi) & np.isfinite(px) & np.isfinite(py) & np.isfinite(pz) & np.isfinite(charge)
#     deta, dphi, px, py, pz, charge, tipos = deta[valid], dphi[valid], px[valid], py[valid], pz[valid], charge[valid], tipos[valid]

#     fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
#     norm_charge = matplotlib.colors.Normalize(vmin=np.min(charge), vmax=np.max(charge))
#     for tipo in ["photon", "electron", "muon", "charged_hadron", "neutral_hadron", "other"]:
#         sel = (tipos == tipo)
#         if not np.any(sel):
#             continue
#         ax.scatter(deta[sel], dphi[sel],
#                    marker=_shape_map[tipo],
#                    c=charge[sel], cmap=cmap_charge, norm=norm_charge,
#                    s=size, alpha=alpha, label=tipo)

#     pT = np.hypot(px, py); pT[pT == 0] = 1.0
#     dx = (px / pT) * scale_quiver; dy = (py / pT) * scale_quiver
#     norm_pz = matplotlib.colors.Normalize(vmin=np.min(pz), vmax=np.max(pz))
#     Q = ax.quiver(deta, dphi, dx, dy, pz,
#                   cmap=cmap_quiver, norm=norm_pz, angles="xy",
#                   scale_units="xy", scale=1, width=0.003, alpha=alpha * 0.9)

#     cbar_pz = fig.colorbar(Q, ax=ax, fraction=0.046, pad=0.02); cbar_pz.set_label("p$_z$")
#     sm_charge = matplotlib.cm.ScalarMappable(norm=norm_charge, cmap=plt.get_cmap(cmap_charge)); sm_charge.set_array([])
#     cbar_ch = fig.colorbar(sm_charge, ax=ax, fraction=0.046, pad=0.10); cbar_ch.set_label("charge")

#     ax.set_xlabel(r"$\Delta \eta$"); ax.set_ylabel(r"$\Delta \phi$")
#     ax.set_title(title or f"Jet #{jet_index}: particles in $(\Delta \eta, \Delta \phi)$", loc="center", pad=8)
#     ax.legend(frameon=True, title="type", loc="upper right"); ax.grid(True, alpha=0.3)

#     annotate_experiment(ax, experiment=experiment, status="Preliminary",
#                         sqrt_s_label=sqrt_s_label, lumi_label=lumi_label)
#     if add_watermark:
#         watermark(ax)
#     if save_as:
#         save_figure(fig, save_as)
#     plt.show()


# @decorador_cms
# def plot_jet_particles_3d(ak_array,
#                           jet_index: int,
#                           size: int = 30,
#                           alpha: float = 0.85,
#                           cmap: str = "bwr",
#                           figsize=(7, 6),
#                           experiment: str = "CMS",
#                           sqrt_s_label: str | None = r"$\sqrt{s}=13.6\,\mathrm{TeV}$",
#                           lumi_label: str | None = None,
#                           add_watermark: bool = False,
#                           title: str | None = None,
#                           save_as: str | None = None) -> None:
#     set_plot_style()

#     def _get(field):
#         return ak.to_numpy(ak_array[field][jet_index]) if field in _lista_campos(ak_array) else None

#     px = _get("part_px"); py = _get("part_py"); pz = _get("part_pz")
#     if any(v is None for v in [px, py, pz]):
#         raise ValueError("Faltan campos requeridos para plot_jet_particles_3d (px, py, pz).")
#     tipos = _particle_type_labels(ak_array, jet_index)

#     valid = np.isfinite(px) & np.isfinite(py) & np.isfinite(pz)
#     px, py, pz, tipos = px[valid], py[valid], pz[valid], tipos[valid]

#     fig = plt.figure(figsize=figsize); ax = fig.add_subplot(111, projection="3d")
#     norm = matplotlib.colors.Normalize(vmin=float(np.min(pz)), vmax=float(np.max(pz)))
#     for tipo in np.unique(tipos):
#         sel = (tipos == tipo)
#         if not np.any(sel):
#             continue
#         sc = ax.scatter(px[sel], py[sel], pz[sel],
#                         marker=_shape_map.get(tipo, "x"),
#                         c=pz[sel], cmap=cmap, norm=norm,
#                         s=size, alpha=alpha, label=tipo)

#     ax.set_xlabel("$p_x$"); ax.set_ylabel("$p_y$"); ax.set_zlabel("$p_z$")
#     ax.set_title(title or f"Jet #{jet_index}: particles in momentum space", loc="center", pad=8)
#     ax.legend(frameon=True, title="type", loc="upper left")
#     cbar = fig.colorbar(sc, ax=ax, shrink=0.7); cbar.set_label("$p_z$")

#     ax.text2D(0.01, 1.02, "", transform=ax.transAxes)
#     annotate_experiment(ax, experiment=experiment, status="Preliminary",
#                         sqrt_s_label=sqrt_s_label, lumi_label=lumi_label)
#     if add_watermark:
#         ax.text2D(0.75, 0.05, "ANALYSIS IN PROGRESS", transform=ax.transAxes,
#                   ha="center", va="center", fontsize=plt.rcParams["axes.titlesize"] + 4,
#                   alpha=0.12, rotation=25, color="gray")
#     if save_as:
#         save_figure(fig, save_as)
#     plt.show()




# -*- coding: utf-8 -*-
"""
Herramientas de plotting HEP (estilo neutro):
- Histogramas 1D desde awkward (campos escalares o jagged)
- Selección por partícula: PDG / carga / filtros por campos (jagged)
- Selección por jet: sample / decay (escalares o jagged)
- Conteo / suma / promedio por jet a partir de variables por partícula
- Histogramas por partícula agrupados por decay del jet
- Visualización 2D (Δη, Δφ) y 3D (px, py, pz) para un jet específico

Requisitos: numpy, awkward, matplotlib (opcional: seaborn)
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager

import numpy as np
import awkward as ak
import matplotlib
import matplotlib.pyplot as plt

# (opcional) seaborn para una grilla suave
try:
    import seaborn as sns
    _HAVE_SEABORN = True
except Exception:
    sns = None
    _HAVE_SEABORN = False


# =========================================================
# Estilo global (neutro)
# =========================================================
def set_plot_style(font_size: int = 15, use_tex: bool = False) -> None:
    """Estilo general limpio (sin estilos de experimento)."""
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 300

    plt.rcParams["font.size"] = font_size
    plt.rcParams["axes.titlesize"] = font_size + 1
    plt.rcParams["axes.labelsize"] = font_size
    plt.rcParams["xtick.labelsize"] = font_size - 1
    plt.rcParams["ytick.labelsize"] = font_size - 1
    plt.rcParams["legend.fontsize"] = max(font_size - 1, 10)

    plt.rcParams["text.usetex"] = bool(use_tex)
    plt.rcParams["font.family"] = "serif" if use_tex else "DejaVu Sans"

    if _HAVE_SEABORN:
        sns.set_theme(style="whitegrid", context="talk")


@contextmanager
def aplicar_estilo(font_size: int = 15, use_tex: bool = False):
    """Context manager para aplicar estilo y restaurar rcParams."""
    rc_backup = plt.rcParams.copy()
    try:
        set_plot_style(font_size=font_size, use_tex=use_tex)
        yield
    finally:
        plt.rcParams.update(rc_backup)


def watermark(ax: plt.Axes,
              text: str = "analysis in progress",
              alpha: float = 0.12,
              fontsize: int | None = None) -> None:
    """Marca de agua tenue (opcional)."""
    fs = fontsize or (plt.rcParams["axes.titlesize"] + 6)
    ax.text(
        0.5, 0.5, text.upper(),
        transform=ax.transAxes,
        ha="center", va="center",
        fontsize=fs, alpha=alpha,
        rotation=30, color="gray",
    )


def save_figure(fig: plt.Figure,
                path_base: str,
                formats: tuple[str, ...] = ("png", "pdf"),
                tight: bool = True) -> None:
    """Guarda figura en múltiples formatos."""
    if tight and not getattr(fig, "get_constrained_layout", lambda: False)():
        fig.tight_layout()

    for ext in formats:
        fig.savefig(f"{path_base}.{ext}", bbox_inches="tight")


# =========================================================
# Tau decay modes
# =========================================================
TAU_DM_ID2NAME = {
     0: "OneProng0PiZero",
     1: "OneProng1PiZero",
     2: "OneProng2PiZero",
     3: "OneProng3PiZero",
     4: "OneProng4PiZero",
     5: "OneProngNPiZero",
     6: "Other6",
     7: "Other7",
     8: "Other8",
     9: "Other9",
    10: "ThreeProng0PiZero",
    11: "ThreeProng1PiZero",
    12: "ThreeProng2PiZero",
    13: "ThreeProng3PiZero",
    14: "ThreeProngNPiZero",
    15: "RareDecayMode",
}
TAU_DM_NAME2ID = {v: k for k, v in TAU_DM_ID2NAME.items()}

DECAY_LATEX = {
    "OneProng0PiZero":   r"1\text{-prong},\,0\pi^{0}",
    "OneProng1PiZero":   r"1\text{-prong},\,1\pi^{0}",
    "OneProng2PiZero":   r"1\text{-prong},\,2\pi^{0}",
    "OneProng3PiZero":   r"1\text{-prong},\,3\pi^{0}",
    "OneProng4PiZero":   r"1\text{-prong},\,4\pi^{0}",
    "OneProngNPiZero":   r"1\text{-prong},\,N\pi^{0}",
    "ThreeProng0PiZero": r"3\text{-prong},\,0\pi^{0}",
    "ThreeProng1PiZero": r"3\text{-prong},\,1\pi^{0}",
    "ThreeProng2PiZero": r"3\text{-prong},\,2\pi^{0}",
    "ThreeProng3PiZero": r"3\text{-prong},\,3\pi^{0}",
    "ThreeProngNPiZero": r"3\text{-prong},\,N\pi^{0}",
    "Other6":            r"\text{other-6}",
    "Other7":            r"\text{other-7}",
    "Other8":            r"\text{other-8}",
    "Other9":            r"\text{other-9}",
    "RareDecayMode":     r"\text{rare}",
}


def decay_id_to_name(dm_id) -> str:
    try:
        i = int(dm_id)
        return TAU_DM_ID2NAME.get(i, f"DM{i}")
    except Exception:
        return str(dm_id)


def decay_id_to_latex(dm_id) -> str:
    name = decay_id_to_name(dm_id)
    return DECAY_LATEX.get(name, rf"\texttt{{{name}}}")


# =========================================================
# Helpers Awkward / campos / tipos
# =========================================================
def _lista_campos(ak_array) -> list[str]:
    try:
        return list(ak.fields(ak_array))
    except Exception:
        return []


def _ak_to_numpy_1d(arr) -> np.ndarray:
    """Flatten + to_numpy + filtra no-finitos (para hist)."""
    if isinstance(arr, (ak.Array, ak.highlevel.Array)):
        try:
            flat = ak.flatten(arr, axis=None)
        except Exception:
            flat = arr
        out = ak.to_numpy(flat)
    else:
        out = np.asarray(arr)
    out = out[np.isfinite(out)]
    return out


def _ordered_unique_labels(ak_array, label_field: str) -> np.ndarray:
    labs = ak.to_numpy(ak_array[label_field])
    uniq, first_idx = np.unique(labs, return_index=True)
    return uniq[np.argsort(first_idx)]


def _detect_field(ak_array, candidatos: list[str]) -> str | None:
    campos = set(_lista_campos(ak_array))
    for c in candidatos:
        if c in campos:
            return c
    return None


def _is_jagged(arr) -> bool:
    try:
        return "var" in str(ak.type(arr)).lower()
    except Exception:
        return False


def _try_cast_int(arr):
    try:
        arr_int = ak.values_astype(arr, np.int64)
        return True, arr_int
    except Exception:
        return False, None


def _to_list(x):
    if x is None:
        return None
    if isinstance(x, (list, tuple, set, np.ndarray)):
        return list(x)
    return [x]


def _which_label_field(ak_array, label_field: str) -> str:
    """Si label_field no existe, intenta alternativas típicas."""
    if label_field in _lista_campos(ak_array):
        return label_field
    for cand in ["origin", "label", "y", "process", "class"]:
        if cand in _lista_campos(ak_array):
            return cand
    return label_field  # lo dejamos, y fallará más adelante si realmente no existe


# =========================================================
# PDG helpers
# =========================================================
PDG_MAP = {
    "electron": 11, "positron": -11,
    "muon": 13, "antimuon": -13,
    "tau_minus": 15, "tau_plus": -15,
    "photon": 22, "gamma": 22, "gluon": 21,
    "pi_plus": 211, "pi_minus": -211, "pi0": 111,
    "pion_plus": 211, "pion_minus": -211,
    "K_plus": 321, "K_minus": -321, "K_long": 130, "K_short": 310,
    "proton": 2212, "antiproton": -2212, "neutron": 2112, "antineutron": -2112,
    "W_plus": 24, "W_minus": -24, "Z0": 23, "Higgs": 25,
}
INV_PDG_MAP = {v: k for k, v in PDG_MAP.items()}

PDG_LATEX = {
    "electron": r"e^{-}", "positron": r"e^{+}",
    "muon": r"\mu^{-}",   "antimuon": r"\mu^{+}",
    "tau_minus": r"\tau^{-}", "tau_plus": r"\tau^{+}",
    "photon": r"\gamma", "gamma": r"\gamma", "gluon": r"g",
    "pi_plus": r"\pi^{+}", "pi_minus": r"\pi^{-}", "pi0": r"\pi^{0}",
    "pion_plus": r"\pi^{+}", "pion_minus": r"\pi^{-}",
    "K_plus": r"K^{+}", "K_minus": r"K^{-}",
    "K_long": r"K^{0}_{L}", "K_short": r"K^{0}_{S}",
    "proton": r"p", "antiproton": r"\bar{p}",
    "neutron": r"n", "antineutron": r"\bar{n}",
    "W_plus": r"W^{+}", "W_minus": r"W^{-}",
    "Z0": r"Z^{0}", "Higgs": r"H",
}

PDG_CANDIDATOS = [
    "reco_cand_pdg", "reco_cand_pdgid", "reco_cand_pdg_id",
    "part_pdg", "part_pdgid", "part_pdgId", "part_pid",
    "pdg", "pdgid", "pdgId", "pid",
]
CHARGE_CANDIDATOS = [
    "reco_cand_charge", "part_charge", "charge", "q", "reco_cand_q",
]


def _pdg_item_to_latex(item):
    if isinstance(item, str):
        if item in PDG_LATEX:
            return PDG_LATEX[item]
        if item in PDG_MAP and PDG_MAP[item] in INV_PDG_MAP:
            return PDG_LATEX.get(INV_PDG_MAP[PDG_MAP[item]], rf"\mathrm{{{item}}}")
        try:
            code = int(item)
            name = INV_PDG_MAP.get(code, None)
            return PDG_LATEX.get(name, rf"{code}")
        except Exception:
            return rf"\mathrm{{{item}}}"
    try:
        code = int(item)
        name = INV_PDG_MAP.get(code, None)
        return PDG_LATEX.get(name, rf"{code}")
    except Exception:
        return rf"\mathrm{{{item}}}"


def _isin_jagged(arr, allowed_values):
    """Versión simple de isin para jagged (OR explícito)."""
    allowed_values = list(allowed_values) if allowed_values is not None else []
    if len(allowed_values) == 0:
        return (arr != arr)  # todo False

    mask = (arr == allowed_values[0])
    for v in allowed_values[1:]:
        mask = mask | (arr == v)
    return mask


# =========================================================
# Máscaras: selección por partícula y por jet
# =========================================================
def _build_particle_mask(
    ak_array,
    *,
    pdg_in=None,
    charge_in=None,
    field_filters=None,
    pdg_field: str | None = None,
    charge_field: str | None = None,
):
    """
    Devuelve una máscara jagged [jet][particle] o None si no se pidió nada.
    - pdg_in: lista/valor de PDG codes o strings (ej: "muon", 13)
    - charge_in: lista/valor de cargas (ej: -1, +1)
    - field_filters: dict {campo: allowed}, donde:
        * allowed puede ser callable(arr)->mask
        * o tupla (op, thr) con op en {>,>=,<,<=,==,!=}
        * o una lista de valores (isin)
    """
    masks = []

    if pdg_field is None and pdg_in is not None:
        pdg_field = _detect_field(ak_array, PDG_CANDIDATOS)
        if pdg_field is None:
            campos = ", ".join(_lista_campos(ak_array))
            raise ValueError(
                "Se pidió filtrar por PDG pero no se detectó un campo PDG. "
                "Pasa explícitamente pdg_field='part_pdgId' (u otro valido). "
                f"Campos: [{campos}]"
            )

    if charge_field is None and charge_in is not None:
        charge_field = _detect_field(ak_array, CHARGE_CANDIDATOS)
        if charge_field is None:
            campos = ", ".join(_lista_campos(ak_array))
            raise ValueError(
                "Se pidió filtrar por carga pero no se detectó un campo de carga. "
                "Pasa explícitamente charge_field='part_charge' (u otro válido). "
                f"Campos: [{campos}]"
            )

    # PDG
    if pdg_in is not None:
        pdg_in = _to_list(pdg_in)
        codes = []
        for item in pdg_in:
            if isinstance(item, str) and item in PDG_MAP:
                codes.append(PDG_MAP[item])
            else:
                try:
                    codes.append(int(item))
                except Exception:
                    codes.append(item)

        pdg_arr = ak_array[pdg_field]
        try:
            pdg_arr_cmp = ak.values_astype(pdg_arr, np.int64)
            codes_cmp = np.array([int(x) for x in codes], dtype=np.int64)
        except Exception:
            pdg_arr_cmp = ak.values_astype(pdg_arr, np.str_)
            codes_cmp = np.array([str(x) for x in codes], dtype=object)

        masks.append(_isin_jagged(pdg_arr_cmp, codes_cmp))

    # carga
    if charge_in is not None:
        charge_in = [int(v) for v in _to_list(charge_in)]
        ch_arr = ak.values_astype(ak_array[charge_field], np.int64)
        masks.append(_isin_jagged(ch_arr, np.array(charge_in, dtype=np.int64)))

    # filtros genéricos
    if field_filters:
        for field, allowed in field_filters.items():
            if field not in _lista_campos(ak_array):
                warnings.warn(f"[field_filters] El campo '{field}' no existe. Se ignora.")
                continue

            arr = ak_array[field]
            if callable(allowed):
                mask_tmp = allowed(arr)
            elif isinstance(allowed, tuple) and len(allowed) == 2 and allowed[0] in (">", ">=", "<", "<=", "==", "!="):
                op, thr = allowed
                if op == ">":    mask_tmp = arr > thr
                elif op == ">=": mask_tmp = arr >= thr
                elif op == "<":  mask_tmp = arr < thr
                elif op == "<=": mask_tmp = arr <= thr
                elif op == "==": mask_tmp = arr == thr
                else:            mask_tmp = arr != thr
            else:
                allowed_list = _to_list(allowed)
                mask_tmp = _isin_jagged(arr, np.array(allowed_list, dtype=object))

            masks.append(mask_tmp)

    if not masks:
        return None

    m = masks[0]
    for mm in masks[1:]:
        m = (m & mm)
    return m


def _map_decay_vals_to_ints(valores):
    ints = []
    it = (list(valores) if not isinstance(valores, (list, tuple, set, np.ndarray)) else valores)
    for v in it:
        if isinstance(v, (int, np.integer)):
            ints.append(int(v))
        else:
            s = str(v)
            if s in TAU_DM_NAME2ID:
                ints.append(int(TAU_DM_NAME2ID[s]))
            else:
                try:
                    ints.append(int(s))
                except Exception:
                    pass
    return ints


def _build_jet_mask(
    ak_array,
    *,
    sample_in=None,
    decay_in=None,
    sample_field=None,
    decay_field=None,
):
    """
    Devuelve máscara 1D por-jet combinando (AND):
      - sample_field ∈ sample_in
      - decay_field  ∈ decay_in
    Soporta columnas escalares o jagged.
    """
    campos = set(_lista_campos(ak_array))
    masks = []

    if sample_in is not None and sample_field is None:
        for cand in ["df_name", "sample", "dataset", "file"]:
            if cand in campos:
                sample_field = cand
                break

    if decay_in is not None and decay_field is None:
        for cand in ["gen_jet_tau_decaymode", "tau_decaymode", "tau_decayMode"]:
            if cand in campos:
                decay_field = cand
                break

    def _mask_in_scalar_strings(arr_1d, valores):
        arr_np = ak.to_numpy(arr_1d)
        return np.isin(arr_np.astype(str), [str(v) for v in valores])

    def _mask_in(field, valores):
        if field is None or valores is None or field not in campos:
            return None

        arr = ak_array[field]
        it = (valores if isinstance(valores, (list, tuple, set, np.ndarray)) else [valores])

        # helper: jagged string
        def _jagged_str_in(arr_jag, it_vals):
            arr_f = ak.fill_none(arr_jag, [])
            counts = ak.to_numpy(ak.num(arr_f, axis=1))
            flat = ak.to_numpy(ak.flatten(arr_f))
            flat_s = np.asarray(flat).astype(str)
            arr_s = ak.Array(ak.unflatten(flat_s, counts))

            m = None
            for v in it_vals:
                comp = (arr_s == str(v))
                m = comp if m is None else (m | comp)
            m1d = ak.fill_none(ak.any(m, axis=1), False)
            return ak.to_numpy(m1d)

        # sample: generalmente string
        if field == sample_field:
            if _is_jagged(arr):
                return _jagged_str_in(arr, it)
            return _mask_in_scalar_strings(arr, it)

        # decay: suele ser int, pero soporta string
        if field == decay_field:
            is_num, arr_int = _try_cast_int(arr)
            if is_num:
                allowed = _map_decay_vals_to_ints(it)
                if _is_jagged(arr_int):
                    m = None
                    for v in allowed:
                        comp = (arr_int == v)
                        m = comp if m is None else (m | comp)
                    m1d = ak.fill_none(ak.any(m, axis=1), False)
                    return ak.to_numpy(m1d)
                return np.isin(ak.to_numpy(arr_int), np.array(allowed, dtype=np.int64))

            if _is_jagged(arr):
                return _jagged_str_in(arr, it)
            return _mask_in_scalar_strings(arr, it)

        # genérico
        if _is_jagged(arr):
            is_num2, arr_int2 = _try_cast_int(arr)
            if is_num2:
                allowed = []
                for v in it:
                    try:
                        allowed.append(int(v))
                    except Exception:
                        pass
                m = None
                for v in allowed:
                    comp = (arr_int2 == v)
                    m = comp if m is None else (m | comp)
                m1d = ak.fill_none(ak.any(m, axis=1), False)
                return ak.to_numpy(m1d)
            return _jagged_str_in(arr, it)

        is_num3, arr_int3 = _try_cast_int(arr)
        if is_num3:
            allowed = []
            for v in it:
                try:
                    allowed.append(int(v))
                except Exception:
                    pass
            return np.isin(ak.to_numpy(arr_int3), np.array(allowed, dtype=np.int64))

        return _mask_in_scalar_strings(arr, it)

    m_sample = _mask_in(sample_field, sample_in)
    m_decay = _mask_in(decay_field, decay_in)

    for m in (m_sample, m_decay):
        if m is not None:
            masks.append(m)

    if not masks:
        return None

    m = masks[0]
    for mm in masks[1:]:
        m = (m & mm)
    return m


# =========================================================
# Hist general (Awkward escalar o jagged)
# =========================================================
def hist(
    ak_array,
    column: str,
    label_field: str = "origin",
    bins: int | np.ndarray = 50,
    alpha: float = 0.9,
    density: bool = True,
    value_range: tuple[float, float] | None = None,
    mode: str = "overlay",     # "overlay" | "grouped" | "subplots"
    figsize=(7, 5.5),
    logx: bool = False,
    logy: bool = False,
    title: str | None = None,
    weights_field: str | None = None,
    save_as: str | None = None,
    add_watermark: bool = False,
    font_size: int = 15,
    use_tex: bool = False,
) -> None:
    """
    Histograma 1D de un campo 'column'. Soporta:
      - column escalar por jet
      - column jagged por partícula (se aplana)
    Agrupa por 'label_field' (por jet).
    """
    with aplicar_estilo(font_size=font_size, use_tex=use_tex):
        label_field = _which_label_field(ak_array, label_field)

        if label_field not in _lista_campos(ak_array):
            raise ValueError(f"label_field='{label_field}' no existe en el array.")

        if column not in _lista_campos(ak_array):
            raise ValueError(f"column='{column}' no existe en el array.")

        labels = _ordered_unique_labels(ak_array, label_field)

        # edges globales
        if isinstance(bins, int):
            all_vals = _ak_to_numpy_1d(ak_array[column])
            if value_range is not None:
                vmin, vmax = value_range
                edges = np.linspace(vmin, vmax, bins + 1)
            else:
                edges = np.histogram_bin_edges(all_vals, bins=bins)
        else:
            edges = np.asarray(bins)

        def get_vals_and_w(label):
            mask = (ak_array[label_field] == label)
            arr = ak_array[column][mask]
            vals = _ak_to_numpy_1d(arr)

            if value_range is not None:
                vmin, vmax = value_range
                vals = vals[(vals >= vmin) & (vals <= vmax)]

            if weights_field and (weights_field in _lista_campos(ak_array)):
                w = _ak_to_numpy_1d(ak_array[weights_field][mask])
                w = w[: len(vals)] if len(w) != len(vals) else w
            else:
                w = None
            return vals, w

        if mode == "overlay":
            fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
            for lab in labels:
                vals, w = get_vals_and_w(lab)
                ax.hist(
                    vals, bins=edges, weights=w, density=density,
                    histtype="step", lw=1.0, label=str(lab), alpha=alpha
                )
            ax.legend(frameon=True)

        elif mode == "grouped":
            fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
            centers = (edges[:-1] + edges[1:]) / 2
            width = (edges[1] - edges[0]) / (len(labels) + 1)

            for i, lab in enumerate(labels):
                vals, w = get_vals_and_w(lab)
                cts, _ = np.histogram(vals, bins=edges, weights=w, density=density)
                offs = centers - (len(labels) * width) / 2 + i * width + width / 2
                ax.bar(offs, cts, width=width, alpha=alpha, label=str(lab))
            ax.legend(frameon=True)

        elif mode == "subplots":
            fig, axs = plt.subplots(
                1, len(labels),
                figsize=(4 * len(labels), figsize[1]),
                sharey=True,
                constrained_layout=True
            )
            if len(labels) == 1:
                axs = [axs]

            for a, lab in zip(axs, labels):
                vals, w = get_vals_and_w(lab)
                a.hist(vals, bins=edges, weights=w, density=density, histtype="step", lw=1.0, alpha=alpha)
                a.set_title(str(lab))
                a.grid(True, alpha=0.3)
            ax = axs[0]

        else:
            raise ValueError("mode debe ser 'overlay', 'grouped' o 'subplots'")

        if logx:
            ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")

        ax.set_xlabel(column)
        ax.set_ylabel("Density" if density else "Count")
        ax.set_title(title or f"Distribution of {column}", loc="center", pad=8)

        if add_watermark:
            watermark(ax)

        if save_as:
            save_figure(fig, save_as)

        plt.show()


# =========================================================
# Conteo/suma/promedio por jet con selección por partícula
# =========================================================
def plot_particle_counts_per_jet(
    ak_array,
    part_field: str | None = None,
    label_field: str = "origin",
    *,
    bins=50,
    alpha=0.9,
    density=False,
    mode="overlay",           # "overlay" | "grouped" | "subplots"
    plot_range=None,
    label_names=None,
    count_mode="count",       # "count" | "sum" | "mean"
    pdg_in=None,
    charge_in=None,
    field_filters=None,
    pdg_field: str | None = None,
    charge_field: str | None = None,
    # filtros por-jet
    sample_in=None,
    sample_field: str | None = None,
    decay_in=None,
    decay_field: str | None = None,
    figsize=(7, 5.5),
    logx: bool = False,
    logy: bool = False,
    title: str | None = None,
    save_as: str | None = None,
    mostrar_seleccion: bool = True,
    seleccion_loc: str = "upper right",
    add_watermark: bool = False,
    font_size: int = 15,
    use_tex: bool = False,
):
    """Hist por-jet: número/suma/promedio de una selección por partícula (jagged) por jet."""
    with aplicar_estilo(font_size=font_size, use_tex=use_tex):
        label_field = _which_label_field(ak_array, label_field)

        jets_global_mask = _build_jet_mask(
            ak_array,
            sample_in=sample_in,
            decay_in=decay_in,
            sample_field=sample_field,
            decay_field=decay_field,
        )

        # labels ordenados
        labs_np = ak.to_numpy(ak_array[label_field])
        unique_vals, first_idx = np.unique(labs_np, return_index=True)
        labels = unique_vals[np.argsort(first_idx)]

        # nombres
        if label_names is None:
            name_of = {lab: str(lab) for lab in labels}
        elif isinstance(label_names, dict):
            name_of = {lab: label_names.get(lab, str(lab)) for lab in labels}
        else:
            if len(label_names) != len(labels):
                raise ValueError("label_names debe coincidir en largo con labels.")
            name_of = {lab: label_names[i] for i, lab in enumerate(labels)}

        mask_particles = _build_particle_mask(
            ak_array,
            pdg_in=pdg_in,
            charge_in=charge_in,
            field_filters=field_filters,
            pdg_field=pdg_field,
            charge_field=charge_field,
        )

        def _buscar_campo_jagged_base():
            for c in ["part_charge", "part_pt", "part_px", "part_py", "part_pz",
                      "reco_cand_charge", "reco_cand_pdg", "reco_cand_pt"]:
                if c in _lista_campos(ak_array):
                    return c
            for f in _lista_campos(ak_array):
                try:
                    if "var" in str(ak.type(ak_array[f])).lower():
                        return f
                except Exception:
                    pass
            return None

        def _values_per_jet_for_label(lab):
            jets_mask = (ak_array[label_field] == lab)
            if jets_global_mask is not None:
                jets_mask = jets_mask & jets_global_mask

            base_field = part_field if (part_field and part_field in _lista_campos(ak_array)) else _buscar_campo_jagged_base()
            if base_field is None:
                raise ValueError("No se encontró un campo jagged para dimensionar el conteo.")

            if count_mode == "count":
                if mask_particles is None:
                    vals = ak.num(ak_array[base_field][jets_mask], axis=1)
                else:
                    vals = ak.sum(mask_particles[jets_mask], axis=1)
                return ak.to_numpy(vals)

            if part_field is None:
                raise ValueError("Para 'sum' o 'mean' debes pasar 'part_field' numérico.")

            arr = ak_array[part_field][jets_mask]
            if mask_particles is None:
                if count_mode == "sum":
                    vals = ak.sum(arr, axis=1)
                else:
                    counts = ak.num(arr, axis=1)
                    sums = ak.sum(arr, axis=1)
                    vals = ak.where(counts > 0, sums / counts, 0)
            else:
                m = mask_particles[jets_mask]
                sums = ak.sum(ak.where(m, arr, 0), axis=1)
                if count_mode == "sum":
                    vals = sums
                else:
                    counts = ak.sum(m, axis=1)
                    vals = ak.where(counts > 0, sums / counts, 0)

            return ak.to_numpy(vals)

        counts_by_label = {lab: _values_per_jet_for_label(lab) for lab in labels}

        # edges
        if plot_range is not None:
            vmin, vmax = plot_range
            edges = np.linspace(vmin, vmax, int(bins) + 1)
        else:
            mins = [np.min(v) for v in counts_by_label.values() if v.size > 0]
            maxs = [np.max(v) for v in counts_by_label.values() if v.size > 0]
            if not mins:
                print("No hay datos para graficar.")
                return
            vmin, vmax = float(np.min(mins)), float(np.max(maxs))
            if vmin == vmax:
                vmin -= 0.5
                vmax += 0.5
            edges = np.linspace(vmin, vmax, int(bins) + 1)

        # plot
        if mode == "overlay":
            fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
            for lab, vals in counts_by_label.items():
                ax.hist(vals, bins=edges, alpha=alpha, density=density, label=name_of[lab], histtype="step", lw=1.0)
            ax.legend(frameon=True)

        elif mode == "grouped":
            fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
            centers = (edges[:-1] + edges[1:]) / 2
            width = (edges[1] - edges[0]) / (len(labels) + 1)

            for i, lab in enumerate(labels):
                cts, _ = np.histogram(counts_by_label[lab], bins=edges, density=density)
                offs = centers - (len(labels) * width) / 2 + i * width + width / 2
                ax.bar(offs, cts, width=width, alpha=alpha, label=name_of[lab])
            ax.legend(frameon=True)

        elif mode == "subplots":
            fig, axs = plt.subplots(
                1, len(labels),
                figsize=(4 * len(labels), figsize[1]),
                sharey=True,
                constrained_layout=True
            )
            if len(labels) == 1:
                axs = [axs]

            for a, lab in zip(axs, labels):
                vals = counts_by_label[lab]
                a.hist(vals, bins=edges, alpha=alpha, density=density, histtype="step", lw=1.0)
                a.set_title(name_of[lab])
                a.grid(True, alpha=0.3)
            ax = axs[0]

        else:
            raise ValueError("mode debe ser 'overlay', 'grouped' o 'subplots'")

        if logx:
            ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")

        base_x_label = {
            "count": "Nº de partículas seleccionadas por jet",
            "sum":   f"Suma de '{part_field}' sobre selección por jet",
            "mean":  f"Promedio de '{part_field}' sobre selección por jet",
        }[count_mode]

        ax.set_xlabel(base_x_label)
        ax.set_ylabel("Density" if density else "Count")
        ax.set_title(title or "Distribución por jet (con selección por partícula)", loc="center", pad=8)

        if add_watermark:
            watermark(ax)

        if mostrar_seleccion and (pdg_in or charge_in or field_filters or sample_in or decay_in):
            texto = _texto_seleccion(pdg_in, charge_in, sample_in, decay_in)
            if texto:
                _poner_caja_seleccion(ax, texto, loc=seleccion_loc, fontsize=None, alpha=0.85)

        if save_as:
            save_figure(fig, save_as)

        plt.show()


def _texto_seleccion(pdg_in, charge_in, sample_in, decay_in) -> str:
    lineas = []

    if pdg_in:
        it = (list(pdg_in) if not isinstance(pdg_in, (list, tuple, set, np.ndarray)) else pdg_in)
        items = [_pdg_item_to_latex(x) for x in it]
        lineas.append(r"$\mathrm{PDG}\in\{\," + r",\,".join(items) + r"\,\}$")

    if charge_in:
        it = (list(charge_in) if not isinstance(charge_in, (list, tuple, set, np.ndarray)) else charge_in)
        chs = []
        for q in it:
            s = f"{int(q)}"
            if not s.startswith("-") and not s.startswith("+"):
                s = f"+{s}"
            chs.append(s)
        lineas.append(r"$q\in\{\," + r",\,".join(chs) + r"\,\}$")

    if sample_in:
        sams = (list(sample_in) if not isinstance(sample_in, (list, tuple, set, np.ndarray)) else sample_in)
        sams_tex = [rf"\texttt{{{str(s)}}}" for s in sams]
        lineas.append(r"$\mathrm{sample}\in\{\," + r",\,".join(sams_tex) + r"\,\}$")

    if decay_in:
        decs = (list(decay_in) if not isinstance(decay_in, (list, tuple, set, np.ndarray)) else decay_in)
        decs_tex = [decay_id_to_latex(d) for d in decs]
        lineas.append(r"$\tau\text{-decay}\in\{\," + r",\,".join(decs_tex) + r"\,\}$")

    return "\n".join(lineas)


def _poner_caja_seleccion(ax, texto, loc="upper right", fontsize=None, alpha=0.85):
    if not texto:
        return

    x, y, ha, va = 0.98, 0.98, "right", "top"
    if loc == "upper left":
        x, y, ha, va = 0.02, 0.98, "left", "top"
    elif loc == "lower right":
        x, y, ha, va = 0.98, 0.02, "right", "bottom"
    elif loc == "lower left":
        x, y, ha, va = 0.02, 0.02, "left", "bottom"

    fs = fontsize or max(plt.rcParams.get("legend.fontsize", 11) - 1, 9)
    ax.text(
        x, y, texto,
        transform=ax.transAxes,
        ha=ha, va=va,
        fontsize=fs,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=alpha),
    )


# =========================================================
# Hist por partícula agrupado por decay (jet -> part)
# =========================================================
def hist_particle_scalar_por_decay(
    ak_array,
    part_field: str,
    decay_field: str = "gen_jet_tau_decaymode",
    *,
    bins: int | np.ndarray = 50,
    density: bool = True,
    logy: bool = True,
    title: str | None = None,
    save_as: str | None = None,
    add_watermark: bool = False,
    font_size: int = 15,
    use_tex: bool = False,
):
    """
    Hist por partícula del campo 'part_field', agrupado por el decaimiento del jet.
    Implementación plana (1D): construye un array temporal con:
      - value: valores numéricos por partícula
      - label: string LaTeX del decay correspondiente
    y llama a hist(..., label_field='label').
    """
    if part_field not in _lista_campos(ak_array):
        raise ValueError(f"'{part_field}' no existe en el array.")
    if decay_field not in _lista_campos(ak_array):
        raise ValueError(f"'{decay_field}' no existe en el array.")

    arr = ak_array[part_field]
    if not _is_jagged(arr):
        raise ValueError(f"'{part_field}' debe ser jagged por partícula.")

    decay_b, arr_b = ak.broadcast_arrays(ak_array[decay_field], arr)

    vals_flat_ak = ak.flatten(arr_b, axis=None)
    dec_flat_np = ak.to_numpy(ak.flatten(decay_b, axis=None))
    labels_list = [decay_id_to_latex(x) for x in dec_flat_np]

    tmp = ak.Array({
        "value": ak.to_numpy(vals_flat_ak),
        "label": labels_list,
    })

    hist(
        tmp,
        column="value",
        label_field="label",
        bins=bins,
        density=density,
        logy=logy,
        title=title or f"{part_field} por partícula (agrupado por decaimiento)",
        save_as=save_as,
        add_watermark=add_watermark,
        font_size=font_size,
        use_tex=use_tex,
    )


# =========================================================
# Azúcar: variable escalar de jet
# =========================================================
def plot_jet_scalar(ak_array, field: str, label_field: str = "origin", **kwargs) -> None:
    return hist(ak_array, column=field, label_field=label_field, **kwargs)


# =========================================================
# Plots 2D/3D de partículas
# =========================================================
_shape_map = {
    "photon": "*",
    "electron": "^",
    "muon": "v",
    "charged_hadron": "o",
    "neutral_hadron": "s",
    "other": "x",
}


def _particle_type_labels(ak_array, jet_idx: int) -> np.ndarray:
    def _get(name):
        return ak.to_numpy(ak_array[name][jet_idx]) if name in _lista_campos(ak_array) else None

    mask_ph = _get("part_isPhoton")
    mask_el = _get("part_isElectron")
    mask_mu = _get("part_isMuon")
    mask_ch = _get("part_isChargedHadron")
    mask_nh = _get("part_isNeutralHadron")

    n = 0
    for m in [mask_ph, mask_el, mask_mu, mask_ch, mask_nh]:
        if m is not None:
            n = len(m)
            break
    if n == 0:
        return np.array([], dtype=object)

    tipos = np.full(n, "other", dtype=object)
    if mask_ph is not None:
        tipos[mask_ph] = "photon"
    if mask_el is not None:
        tipos[mask_el] = "electron"
    if mask_mu is not None:
        tipos[mask_mu] = "muon"
    if mask_ch is not None:
        tipos[mask_ch] = "charged_hadron"
    if mask_nh is not None:
        tipos[mask_nh] = "neutral_hadron"
    return tipos


# def plot_jet_particles_2d(
#     ak_array,
#     jet_index: int,
#     size: int = 40,
#     alpha: float = 0.85,
#     scale_quiver: float = 0.35,
#     cmap_charge: str = "coolwarm",
#     cmap_quiver: str = "viridis",
#     figsize=(7, 6),
#     title: str | None = None,
#     save_as: str | None = None,
#     add_watermark: bool = False,
#     font_size: int = 15,
#     use_tex: bool = False,
# ) -> None:
#     with aplicar_estilo(font_size=font_size, use_tex=use_tex):
#         def _get(field):
#             return ak.to_numpy(ak_array[field][jet_index]) if field in _lista_campos(ak_array) else None

#         deta = _get("part_deta")
#         dphi = _get("part_dphi")
#         px = _get("part_px")
#         py = _get("part_py")
#         pz = _get("part_pz")
#         charge = _get("part_charge")

#         if any(v is None for v in [deta, dphi, px, py, pz, charge]):
#             raise ValueError("Faltan campos requeridos: part_deta, part_dphi, part_px, part_py, part_pz, part_charge.")

#         tipos = _particle_type_labels(ak_array, jet_index)

#         valid = (
#             np.isfinite(deta) & np.isfinite(dphi) &
#             np.isfinite(px) & np.isfinite(py) &
#             np.isfinite(pz) & np.isfinite(charge)
#         )
#         deta, dphi = deta[valid], dphi[valid]
#         px, py, pz = px[valid], py[valid], pz[valid]
#         charge, tipos = charge[valid], tipos[valid]

#         fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

#         norm_charge = matplotlib.colors.Normalize(vmin=float(np.min(charge)), vmax=float(np.max(charge)))
#         for tipo in ["photon", "electron", "muon", "charged_hadron", "neutral_hadron", "other"]:
#             sel = (tipos == tipo)
#             if not np.any(sel):
#                 continue
#             ax.scatter(
#                 deta[sel], dphi[sel],
#                 marker=_shape_map[tipo],
#                 c=charge[sel], cmap=cmap_charge, norm=norm_charge,
#                 s=size, alpha=alpha, label=tipo,
#             )

#         pT = np.hypot(px, py)
#         pT[pT == 0] = 1.0
#         dx = (px / pT) * scale_quiver
#         dy = (py / pT) * scale_quiver

#         norm_pz = matplotlib.colors.Normalize(vmin=float(np.min(pz)), vmax=float(np.max(pz)))
#         Q = ax.quiver(
#             deta, dphi, dx, dy, pz,
#             cmap=cmap_quiver, norm=norm_pz,
#             angles="xy", scale_units="xy", scale=1,
#             width=0.003, alpha=alpha * 0.9,
#         )

#         cbar_pz = fig.colorbar(Q, ax=ax, fraction=0.046, pad=0.02)
#         cbar_pz.set_label("p$_z$")

#         sm_charge = matplotlib.cm.ScalarMappable(norm=norm_charge, cmap=plt.get_cmap(cmap_charge))
#         sm_charge.set_array([])
#         cbar_ch = fig.colorbar(sm_charge, ax=ax, fraction=0.046, pad=0.10)
#         cbar_ch.set_label("charge")

#         ax.set_xlabel(r"$\Delta \eta$")
#         ax.set_ylabel(r"$\Delta \phi$")
#         ax.set_title(title or f"Jet #{jet_index}: particles in $(\Delta \eta, \Delta \phi)$", loc="center", pad=8)
#         ax.legend(frameon=True, title="type", loc="upper right")
#         ax.grid(True, alpha=0.3)

#         if add_watermark:
#             watermark(ax)

#         if save_as:
#             save_figure(fig, save_as)

#         plt.show()

# def plot_jet_particles_2d(
#     ak_array,
#     jet_index: int,
#     size: int = 40,                       # escala base del tamaño
#     alpha: float = 0.85,
#     figsize=(7, 6),
#     title: str | None = None,
#     save_as: str | None = None,
#     add_watermark: bool = False,
#     font_size: int = 15,
#     use_tex: bool = False,
#     energia_field: str | None = None,     # si None, intenta autodetectar o usar proxy desde px,py,pz
#     size_power: float = 0.5,              # tamaño ~ (E / E_med) ^ size_power
#     size_min: float = 8.0,
#     size_max: float = 220.0,
# ) -> None:
#     """
#     Plot 2D de partículas en (Δη, Δφ):

#       - Coordenadas: (Δη, Δφ) = dirección de vuelo.
#       - Tamaño ∝ energía de la partícula.
#       - Forma del marcador:
#           hadron   -> círculo (o)
#           electrón -> triángulo hacia arriba (^)
#           muón     -> triángulo hacia abajo (v)
#           fotón    -> pentágono (p)
#       - Sólido vs hueco:
#           cargado  -> marcador sólido
#           neutro   -> marcador hueco (solo borde)
#     """
#     with aplicar_estilo(font_size=font_size, use_tex=use_tex):
#         campos = set(_lista_campos(ak_array))

#         def _get(field):
#             return ak.to_numpy(ak_array[field][jet_index]) if field in campos else None

#         # -------------------------
#         # Coordenadas y carga
#         # -------------------------
#         deta   = _get("part_deta")
#         dphi   = _get("part_dphi")
#         charge = _get("part_charge")

#         if any(v is None for v in [deta, dphi, charge]):
#             raise ValueError("Faltan campos requeridos: part_deta, part_dphi, part_charge.")

#         # envolver Δφ a [-π, π] para un plot más estándar
#         dphi = (dphi + np.pi) % (2 * np.pi) - np.pi

#         # -------------------------
#         # Energía (para el tamaño)
#         # -------------------------
#         if energia_field is None:
#             candidatos_E = [
#                 "part_energy", "part_E", "part_e", "part_energy_raw",
#                 "reco_cand_energy", "reco_cand_E", "reco_cand_e",
#                 "energy", "E",
#             ]
#             energia_field = next((c for c in candidatos_E if c in campos), None)

#         energia = _get(energia_field) if energia_field is not None else None

#         # Si no hay energía explícita, usamos |p| como proxy (requiere px,py,pz)
#         if energia is None:
#             px, py, pz = _get("part_px"), _get("part_py"), _get("part_pz")
#             if px is not None and py is not None and pz is not None:
#                 energia = np.sqrt(px * px + py * py + pz * pz)
#             else:
#                 raise ValueError(
#                     "No pude obtener energía. Pasa energia_field='part_energy' (o similar) "
#                     "o asegúrate de tener part_px/part_py/part_pz para usar un proxy."
#                 )

#         energia = np.asarray(energia)
#         charge = np.asarray(charge)

#         # -------------------------
#         # Tipos de partícula → forma
#         # -------------------------
#         is_ph = _get("part_isPhoton")
#         is_el = _get("part_isElectron")
#         is_mu = _get("part_isMuon")

#         n = len(deta)
#         if is_ph is None: is_ph = np.zeros(n, dtype=bool)
#         if is_el is None: is_el = np.zeros(n, dtype=bool)
#         if is_mu is None: is_mu = np.zeros(n, dtype=bool)

#         # prioridad simple: photon > electron > muon > hadron
#         tipo = np.full(n, "hadron", dtype=object)
#         tipo[is_mu] = "muon"
#         tipo[is_el] = "electron"
#         tipo[is_ph] = "photon"

#         marker_por_tipo = {
#             "hadron":   "o",
#             "electron": "^",
#             "muon":     "v",
#             "photon":   "p",
#         }

#         # Colores fijos por tipo (sin info extra)
#         color_por_tipo = {
#             "hadron":   "tab:blue",
#             "electron": "tab:orange",
#             "muon":     "tab:green",
#             "photon":   "tab:red",
#         }

#         # -------------------------
#         # Máscara de datos válidos
#         # -------------------------
#         valid = (
#             np.isfinite(deta) &
#             np.isfinite(dphi) &
#             np.isfinite(energia) &
#             np.isfinite(charge)
#         )

#         deta   = deta[valid]
#         dphi   = dphi[valid]
#         energia = energia[valid]
#         charge  = charge[valid]
#         tipo    = tipo[valid]

#         if len(deta) == 0:
#             raise ValueError(f"Jet #{jet_index}: no hay partículas válidas para graficar.")

#         # -------------------------
#         # Tamaños ∝ energía
#         # -------------------------
#         Epos = np.clip(energia, 0.0, np.quantile(energia, 0.99))
#         if np.any(Epos > 0):
#             Emed = float(np.median(Epos[Epos > 0]))
#         else:
#             Emed = 1.0

#         sizes = size * np.power(np.clip(Epos / Emed, 0.0, 50.0), size_power)
#         sizes = np.clip(sizes, size_min, size_max)

#         # -------------------------
#         # Info de carga: sólido vs hueco
#         # -------------------------
#         charged = np.abs(charge) > 0

#         fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

#         # Dibujamos por tipo, separando cargadas / neutras
#         orden = ["hadron", "electron", "muon", "photon"]
#         for t in orden:
#             m_t = (tipo == t)
#             if not np.any(m_t):
#                 continue

#             mk = marker_por_tipo[t]
#             col = color_por_tipo[t]

#             # Partículas cargadas → marcador sólido
#             m_tc = m_t & charged
#             if np.any(m_tc):
#                 ax.scatter(
#                     deta[m_tc], dphi[m_tc],
#                     marker=mk,
#                     s=sizes[m_tc],
#                     c=col,
#                     alpha=alpha,
#                     edgecolors="k",
#                     linewidths=0.4,
#                     label=None,
#                 )

#             # Partículas neutras → marcador hueco
#             m_tn = m_t & (~charged)
#             if np.any(m_tn):
#                 ax.scatter(
#                     deta[m_tn], dphi[m_tn],
#                     marker=mk,
#                     s=sizes[m_tn],
#                     facecolors="none",
#                     edgecolors=col,
#                     alpha=min(alpha + 0.05, 1.0),
#                     linewidths=1.0,
#                     label=None,
#                 )

#         # -------------------------
#         # Leyenda (tipos + carga)
#         # -------------------------
#         from matplotlib.lines import Line2D
#         handles_tipo = [
#             Line2D([0], [0], marker="o", linestyle="None", color=color_por_tipo["hadron"],
#                    markerfacecolor=color_por_tipo["hadron"], label="hadron"),
#             Line2D([0], [0], marker="^", linestyle="None", color=color_por_tipo["electron"],
#                    markerfacecolor=color_por_tipo["electron"], label="electron"),
#             Line2D([0], [0], marker="v", linestyle="None", color=color_por_tipo["muon"],
#                    markerfacecolor=color_por_tipo["muon"], label="muon"),
#             Line2D([0], [0], marker="p", linestyle="None", color=color_por_tipo["photon"],
#                    markerfacecolor=color_por_tipo["photon"], label="photon"),
#         ]
#         handles_carga = [
#             Line2D([0], [0], marker="o", linestyle="None", color="k",
#                    markerfacecolor="k", label="charged (solid)"),
#             Line2D([0], [0], marker="o", linestyle="None", color="k",
#                    markerfacecolor="none", label="neutral (hollow)"),
#         ]
#         ax.legend(
#             handles=handles_tipo + handles_carga,
#             frameon=True,
#             loc="upper right",
#             title="Legend",
#         )

#         ax.set_xlabel(r"$\Delta \eta$")
#         ax.set_ylabel(r"$\Delta \phi$")
#         ax.set_title(
#             title or f"Jet #{jet_index}: particles in $(\\Delta\\eta, \\Delta\\phi)$",
#             loc="center",
#             pad=8,
#         )
#         ax.grid(True, alpha=0.3)

#         if add_watermark:
#             watermark(ax)

#         if save_as:
#             save_figure(fig, save_as)

#         plt.show()


# def plot_jet_particles_2d(
#     ak_array,
#     jet_index: int,
#     size: int = 40,
#     alpha: float = 0.85,
#     figsize=(7, 6),
#     title: str | None = None,
#     save_as: str | None = None,
#     add_watermark: bool = False,
#     font_size: int = 15,
#     use_tex: bool = False,
#     energia_field: str | None = None,
#     size_power: float = 0.5,
#     size_min: float = 8.0,
#     size_max: float = 220.0,
# ) -> None:
#     """
#     Plot 2D de partículas en (Δη, Δφ):

#     - Coordenadas: (Δη, Δφ)
#     - Tamaño ∝ energía
#     - Forma:
#         hadron   -> círculo (o)
#         electrón -> triángulo arriba (^)
#         muón     -> triángulo abajo (v)
#         fotón    -> pentágono (p)
#     - Sólido vs hueco:
#         cargado  -> sólido
#         neutro   -> hueco
#     - Color:
#         hadrones cargados: rojo (q>0) / azul (q<0)
#         hadrón neutro: gris (borde)
#         leptones: color fijo por tipo
#         fotones: color fijo por tipo (pero huecos, porque q=0)
#     """
#     with aplicar_estilo(font_size=font_size, use_tex=use_tex):
#         campos = set(_lista_campos(ak_array))

#         def _get(field):
#             return ak.to_numpy(ak_array[field][jet_index]) if field in campos else None

#         # # -------------------------
#         # # Jet "tipo" (origin) para el título
#         # # -------------------------

#         origin_val = None
#         if "origin" in campos:
#             try:
#                 origin_val = ak.to_numpy(ak_array["origin"])[jet_index]
#             except Exception:
#                 origin_val = None

#         def _origin_to_latex(orig) -> str:
#             if orig is None:
#                 return r"$\mathrm{jet}$"
#             s = str(orig).strip()
#             # normalizamos a una "clave" simple
#             key = s.lower().replace(" ", "").replace("_", "").replace("-", "")

#             # mapeo EXACTO a lo que realmente tienes en origin
#             mapa = {
#                 "htobb":      r"$H\to b\bar{b}$",
#                 "htocc":      r"$H\to c\bar{c}$",
#                 "htogg":      r"$H\to gg$",
#                 "htoww2q1l":  r"$H\to WW^{*}\to 2q\,1\ell$",
#                 "htoww4q":    r"$H\to WW^{*}\to 4q$",
#                 "ttbar":      r"$t\bar{t}$",
#                 "ttbarlep":   r"$t\bar{t}\,\mathrm{(lep)}$",
#                 "wtoqq":      r"$W\to q\bar{q}'$",
#                 "qcd":        r"$\mathrm{QCD}$",
#             }

#             if key in mapa:
#                 return mapa[key]

#             # fallback genérico: muestra el string tal cual en teletipo
#             return rf"$\texttt{{{s}}}$"

#         origin_latex = _origin_to_latex(origin_val)

#         # -------------------------
#         # Coordenadas y carga
#         # -------------------------
#         deta   = _get("part_deta")
#         dphi   = _get("part_dphi")
#         charge = _get("part_charge")

#         if any(v is None for v in [deta, dphi, charge]):
#             raise ValueError("Faltan campos requeridos: part_deta, part_dphi, part_charge.")

#         dphi = (dphi + np.pi) % (2 * np.pi) - np.pi

#         # -------------------------
#         # Energía (para el tamaño)
#         # -------------------------
#         if energia_field is None:
#             for cand in ["part_energy", "part_E", "part_e", "energy", "E"]:
#                 if cand in campos:
#                     energia_field = cand
#                     break

#         energia = _get(energia_field) if energia_field is not None else None

#         if energia is None:
#             px, py, pz = _get("part_px"), _get("part_py"), _get("part_pz")
#             if px is not None and py is not None and pz is not None:
#                 energia = np.sqrt(px * px + py * py + pz * pz)
#             else:
#                 raise ValueError(
#                     "No pude obtener energía. Pasa energia_field='part_energy' (o similar) "
#                     "o asegúrate de tener part_px/part_py/part_pz para usar un proxy."
#                 )

#         energia = np.asarray(energia)
#         charge  = np.asarray(charge)

#         # -------------------------
#         # Tipos (usamos flags si existen)
#         # -------------------------
#         n = len(deta)

#         is_ph = _get("part_isPhoton")
#         is_el = _get("part_isElectron")
#         is_mu = _get("part_isMuon")
#         is_ch = _get("part_isChargedHadron")
#         is_nh = _get("part_isNeutralHadron")

#         if is_ph is None: is_ph = np.zeros(n, dtype=bool)
#         if is_el is None: is_el = np.zeros(n, dtype=bool)
#         if is_mu is None: is_mu = np.zeros(n, dtype=bool)
#         if is_ch is None: is_ch = np.zeros(n, dtype=bool)
#         if is_nh is None: is_nh = np.zeros(n, dtype=bool)

#         tipo = np.full(n, "hadron", dtype=object)
#         tipo[is_ch | is_nh] = "hadron"
#         tipo[is_mu] = "muon"
#         tipo[is_el] = "electron"
#         tipo[is_ph] = "photon"

#         marker_por_tipo = {"hadron": "o", "electron": "^", "muon": "v", "photon": "p"}

#         # colores fijos (para leptones/fotones); hadrones se redefinen por signo
#         color_por_tipo = {
#             "electron": "tab:orange",
#             "muon": "tab:green",
#             "photon": "tab:gray",
#         }
#         color_had_pos = "tab:red"
#         color_had_neg = "tab:blue"
#         color_had_neu = "tab:gray"

#         # -------------------------
#         # Máscara de válidos
#         # -------------------------
#         valid = np.isfinite(deta) & np.isfinite(dphi) & np.isfinite(energia) & np.isfinite(charge)
#         deta, dphi, energia, charge, tipo = deta[valid], dphi[valid], energia[valid], charge[valid], tipo[valid]

#         if len(deta) == 0:
#             raise ValueError(f"Jet #{jet_index}: no hay partículas válidas para graficar.")

#         # -------------------------
#         # Tamaños ∝ energía (robusto a outliers)
#         # -------------------------
#         Eclip = np.clip(energia, 0.0, np.quantile(energia, 0.99))
#         Emed = float(np.median(Eclip[Eclip > 0])) if np.any(Eclip > 0) else 1.0
#         sizes = size * np.power(np.clip(Eclip / Emed, 0.0, 50.0), size_power)
#         sizes = np.clip(sizes, size_min, size_max)

#         # -------------------------
#         # Carga: sólido vs hueco
#         # -------------------------
#         charged = np.abs(charge) > 0

#         fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

#         orden = ["hadron", "electron", "muon", "photon"]
#         for t in orden:
#             m_t = (tipo == t)
#             if not np.any(m_t):
#                 continue

#             mk = marker_por_tipo[t]

#             # --- color por tipo (default) ---
#             col_default = color_por_tipo.get(t, "k")

#             # --- caso hadrón: color por signo ---
#             if t == "hadron":
#                 m_pos = m_t & charged & (charge > 0)
#                 m_neg = m_t & charged & (charge < 0)
#                 m_neu = m_t & (~charged)

#                 if np.any(m_pos):
#                     ax.scatter(
#                         deta[m_pos], dphi[m_pos],
#                         marker=mk, s=sizes[m_pos],
#                         c=color_had_pos, alpha=alpha,
#                         edgecolors="k", linewidths=0.4,
#                         label=None,
#                     )
#                 if np.any(m_neg):
#                     ax.scatter(
#                         deta[m_neg], dphi[m_neg],
#                         marker=mk, s=sizes[m_neg],
#                         c=color_had_neg, alpha=alpha,
#                         edgecolors="k", linewidths=0.4,
#                         label=None,
#                     )
#                 if np.any(m_neu):
#                     ax.scatter(
#                         deta[m_neu], dphi[m_neu],
#                         marker=mk, s=sizes[m_neu],
#                         facecolors="none",
#                         edgecolors=color_had_neu,
#                         alpha=min(alpha + 0.05, 1.0),
#                         linewidths=1.1,
#                         label=None,
#                     )
#                 continue

#             # --- leptones/fotones: color fijo, sólido vs hueco por charge ---
#             m_tc = m_t & charged
#             if np.any(m_tc):
#                 ax.scatter(
#                     deta[m_tc], dphi[m_tc],
#                     marker=mk, s=sizes[m_tc],
#                     c=col_default, alpha=alpha,
#                     edgecolors="k", linewidths=0.4,
#                     label=None,
#                 )

#             m_tn = m_t & (~charged)
#             if np.any(m_tn):
#                 ax.scatter(
#                     deta[m_tn], dphi[m_tn],
#                     marker=mk, s=sizes[m_tn],
#                     facecolors="none",
#                     edgecolors=col_default,
#                     alpha=min(alpha + 0.05, 1.0),
#                     linewidths=1.1,
#                     label=None,
#                 )

#         # -------------------------
#         # Leyenda (incluye hadron +/- y neutral + regla sólido/hueco)
#         # -------------------------
#         from matplotlib.lines import Line2D
#         handles = [
#             Line2D([0], [0], marker="o", linestyle="None", color=color_had_pos,
#                    markerfacecolor=color_had_pos, markeredgecolor="k", label=r"hadron $q>0$"),
#             Line2D([0], [0], marker="o", linestyle="None", color=color_had_neg,
#                    markerfacecolor=color_had_neg, markeredgecolor="k", label=r"hadron $q<0$"),
#             Line2D([0], [0], marker="o", linestyle="None", color=color_had_neu,
#                    markerfacecolor="none", markeredgecolor=color_had_neu, label=r"hadron $q=0$"),
#             Line2D([0], [0], marker="^", linestyle="None", color=color_por_tipo["electron"],
#                    markerfacecolor=color_por_tipo["electron"], markeredgecolor="k", label="electron"),
#             Line2D([0], [0], marker="v", linestyle="None", color=color_por_tipo["muon"],
#                    markerfacecolor=color_por_tipo["muon"], markeredgecolor="k", label="muon"),
#             Line2D([0], [0], marker="p", linestyle="None", color=color_por_tipo["photon"],
#                    markerfacecolor="none", markeredgecolor=color_por_tipo["photon"], label="photon"),
#         ]
#         ax.legend(handles=handles, frameon=True)
#         # ax.legend(handles=handles, frameon=True, loc="upper right", title="Legend")

#         ax.set_xlabel(r"$\Delta \eta$")
#         ax.set_ylabel(r"$\Delta \phi$")

#         titulo_default = rf"{origin_latex}  particles in $(\Delta\eta,\Delta\phi)$"
#         # titulo_default = rf"{origin_latex}  Jet #{jet_index}  particles in $(\Delta\eta,\Delta\phi)$"
#         ax.set_title(title or titulo_default, loc="center", pad=8)

#         ax.grid(True, alpha=0.3)

#         if add_watermark:
#             watermark(ax)

#         if save_as:
#             save_figure(fig, save_as)

#         plt.show()


def plot_jet_particles_2d(
    ak_array,
    jet_index: int,
    size: int = 40,
    alpha: float = 0.85,
    figsize=(7, 6),
    title: str | None = None,
    save_as: str | None = None,
    add_watermark: bool = False,
    font_size: int = 15,
    use_tex: bool = False,
    energia_field: str | None = None,
    size_power: float = 0.5,
    size_min: float = 8.0,
    size_max: float = 220.0,
) -> None:
    """
    Plot 2D de partículas en (Δη, Δφ):

    - Coordenadas: (Δη, Δφ)
    - Tamaño ∝ energía
    - Forma:
        hadron   -> círculo (o)
        electrón -> triángulo arriba (^)
        muón     -> triángulo abajo (v)
        fotón    -> pentágono (p)
    - Sólido vs hueco:
        cargado  -> sólido
        neutro   -> hueco
    - Color:
        hadrones cargados: rojo (q>0) / azul (q<0)
        hadrón neutro: gris (borde)
        leptones: color fijo por tipo
        fotones: SIEMPRE huecos, borde negro (sin color de relleno)
    """
    with aplicar_estilo(font_size=font_size, use_tex=use_tex):
        campos = set(_lista_campos(ak_array))

        def _get(field):
            return ak.to_numpy(ak_array[field][jet_index]) if field in campos else None

        # -------------------------
        # Jet "tipo" (origin) para el título
        # -------------------------
        origin_val = None
        if "origin" in campos:
            try:
                origin_val = ak_array["origin"][jet_index]
            except Exception:
                origin_val = None

        def _origin_to_latex(orig) -> str:
            if orig is None:
                return r"$\mathrm{jet}$"

            # Desempaquetar si viene como array/lista de largo 1
            if isinstance(orig, (np.ndarray, list, tuple)):
                if len(orig) == 0:
                    return r"$\mathrm{jet}$"
                if len(orig) == 1:
                    orig = orig[0]

            # Manejar bytes -> str
            if isinstance(orig, (bytes, np.bytes_)):
                s = orig.decode("utf-8", errors="ignore").strip()
            else:
                s = str(orig).strip()

            key = s.lower().replace(" ", "").replace("_", "").replace("-", "")

            mapa = {
                # H decays
                "htobb":      r"$H\to b\bar{b}$",
                "htocc":      r"$H\to c\bar{c}$",
                "htogg":      r"$H\to gg$",
                "htoww2q1l":  r"$H\to WW^{*}\to 2q\,1\ell$",
                "htoww4q":    r"$H\to WW^{*}\to 4q$",
                # tops
                "ttbar":      r"$t\bar{t}$",
                "ttbarlep":   r"$t\bar{t}\,\mathrm{(lep)}$",
                # W/Z/QCD genéricos
                "wtoqq":      r"$W\to q\bar{q}'$",
                "ztobb":      r"$Z\to b\bar{b}$",
                "ztocc":      r"$Z\to c\bar{c}$",
                "qcd":        r"$\mathrm{QCD}$",
            }

            if key in mapa:
                return mapa[key]

            # fallback genérico: muestra el string tal cual en teletipo
            return rf"$\texttt{{{s}}}$"

        origin_latex = _origin_to_latex(origin_val)

        # -------------------------
        # Coordenadas y carga
        # -------------------------
        deta   = _get("part_deta")
        dphi   = _get("part_dphi")
        charge = _get("part_charge")

        if any(v is None for v in [deta, dphi, charge]):
            raise ValueError("Faltan campos requeridos: part_deta, part_dphi, part_charge.")

        # Compactar Δφ en (-π, π]
        dphi = (dphi + np.pi) % (2 * np.pi) - np.pi

        # -------------------------
        # Energía (para el tamaño)
        # -------------------------
        if energia_field is None:
            for cand in ["part_energy", "part_E", "part_e", "energy", "E"]:
                if cand in campos:
                    energia_field = cand
                    break

        energia = _get(energia_field) if energia_field is not None else None

        if energia is None:
            px, py, pz = _get("part_px"), _get("part_py"), _get("part_pz")
            if px is not None and py is not None and pz is not None:
                energia = np.sqrt(px * px + py * py + pz * pz)
            else:
                raise ValueError(
                    "No pude obtener energía. Pasa energia_field='part_energy' (o similar) "
                    "o asegúrate de tener part_px/part_py/part_pz para usar un proxy."
                )

        energia = np.asarray(energia, dtype=float)
        charge  = np.asarray(charge,  dtype=float)

        # -------------------------
        # Tipos (usamos flags si existen)
        # -------------------------
        n = len(deta)

        is_ph = _get("part_isPhoton")
        is_el = _get("part_isElectron")
        is_mu = _get("part_isMuon")
        is_ch = _get("part_isChargedHadron")
        is_nh = _get("part_isNeutralHadron")

        if is_ph is None: is_ph = np.zeros(n, dtype=bool)
        if is_el is None: is_el = np.zeros(n, dtype=bool)
        if is_mu is None: is_mu = np.zeros(n, dtype=bool)
        if is_ch is None: is_ch = np.zeros(n, dtype=bool)
        if is_nh is None: is_nh = np.zeros(n, dtype=bool)

        tipo = np.full(n, "hadron", dtype=object)
        tipo[is_ch | is_nh] = "hadron"
        tipo[is_mu] = "muon"
        tipo[is_el] = "electron"
        tipo[is_ph] = "photon"

        marker_por_tipo = {"hadron": "o", "electron": "^", "muon": "v", "photon": "p"}

        # colores fijos (para leptones); fotones serán huecos sin relleno
        color_por_tipo = {
            "electron": "tab:orange",
            "muon": "tab:green",
        }
        color_had_pos = "tab:red"
        color_had_neg = "tab:blue"
        color_had_neu = "tab:gray"

        # -------------------------
        # Máscara de válidos
        # -------------------------
        valid = np.isfinite(deta) & np.isfinite(dphi) & np.isfinite(energia) & np.isfinite(charge)
        deta, dphi, energia, charge, tipo = deta[valid], dphi[valid], energia[valid], charge[valid], tipo[valid]

        if len(deta) == 0:
            raise ValueError(f"Jet #{jet_index}: no hay partículas válidas para graficar.")

        # -------------------------
        # Tamaños ∝ energía (robusto a outliers)
        # -------------------------
        Eclip = np.clip(energia, 0.0, np.quantile(energia, 0.99))
        Emed = float(np.median(Eclip[Eclip > 0])) if np.any(Eclip > 0) else 1.0
        sizes = size * np.power(np.clip(Eclip / Emed, 0.0, 50.0), size_power)
        sizes = np.clip(sizes, size_min, size_max)

        # -------------------------
        # Carga: sólido vs hueco
        # -------------------------
        charged = np.abs(charge) > 0

        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

        orden = ["hadron", "electron", "muon", "photon"]
        for t in orden:
            m_t = (tipo == t)
            if not np.any(m_t):
                continue

            mk = marker_por_tipo[t]

            # ----------------- HADRÓN: color por signo -----------------
            if t == "hadron":
                m_pos = m_t & charged & (charge > 0)
                m_neg = m_t & charged & (charge < 0)
                m_neu = m_t & (~charged)

                if np.any(m_pos):
                    ax.scatter(
                        deta[m_pos], dphi[m_pos],
                        marker=mk, s=sizes[m_pos],
                        c=color_had_pos, alpha=alpha,
                        edgecolors="k", linewidths=0.4,
                        label=None,
                    )
                if np.any(m_neg):
                    ax.scatter(
                        deta[m_neg], dphi[m_neg],
                        marker=mk, s=sizes[m_neg],
                        c=color_had_neg, alpha=alpha,
                        edgecolors="k", linewidths=0.4,
                        label=None,
                    )
                if np.any(m_neu):
                    ax.scatter(
                        deta[m_neu], dphi[m_neu],
                        marker=mk, s=sizes[m_neu],
                        facecolors="none",
                        edgecolors=color_had_neu,
                        alpha=min(alpha + 0.05, 1.0),
                        linewidths=1.1,
                        label=None,
                    )
                continue

            # ----------------- FOTONES: siempre huecos, borde negro -----------------
            if t == "photon":
                m_ph = m_t  # todos los fotones
                if np.any(m_ph):
                    ax.scatter(
                        deta[m_ph], dphi[m_ph],
                        marker=mk, s=sizes[m_ph],
                        facecolors="none",
                        edgecolors="k",
                        alpha=min(alpha + 0.05, 1.0),
                        linewidths=1.1,
                        label=None,
                    )
                continue

            # ----------------- LEPTONES (e, μ): color fijo, sólido vs hueco por q -----------------
            col_default = color_por_tipo.get(t, "k")

            m_tc = m_t & charged
            if np.any(m_tc):
                ax.scatter(
                    deta[m_tc], dphi[m_tc],
                    marker=mk, s=sizes[m_tc],
                    c=col_default, alpha=alpha,
                    edgecolors="k", linewidths=0.4,
                    label=None,
                )

            m_tn = m_t & (~charged)
            if np.any(m_tn):
                ax.scatter(
                    deta[m_tn], dphi[m_tn],
                    marker=mk, s=sizes[m_tn],
                    facecolors="none",
                    edgecolors=col_default,
                    alpha=min(alpha + 0.05, 1.0),
                    linewidths=1.1,
                    label=None,
                )

        # -------------------------
        # Leyenda
        # -------------------------
        from matplotlib.lines import Line2D
        handles = [
            Line2D([0], [0], marker="o", linestyle="None", color=color_had_pos,
                   markerfacecolor=color_had_pos, markeredgecolor="k", label=r"hadron $q>0$"),
            Line2D([0], [0], marker="o", linestyle="None", color=color_had_neg,
                   markerfacecolor=color_had_neg, markeredgecolor="k", label=r"hadron $q<0$"),
            Line2D([0], [0], marker="o", linestyle="None", color=color_had_neu,
                   markerfacecolor="none", markeredgecolor=color_had_neu, label=r"hadron $q=0$"),
            Line2D([0], [0], marker="^", linestyle="None", color=color_por_tipo["electron"],
                   markerfacecolor=color_por_tipo["electron"], markeredgecolor="k", label="electron"),
            Line2D([0], [0], marker="v", linestyle="None", color=color_por_tipo["muon"],
                   markerfacecolor=color_por_tipo["muon"], markeredgecolor="k", label="muon"),
            Line2D([0], [0], marker="p", linestyle="None", color="k",
                   markerfacecolor="none", markeredgecolor="k", label="photon"),
        ]
        ax.legend(handles=handles, frameon=True)

        ax.set_xlabel(r"$\Delta \eta$")
        ax.set_ylabel(r"$\Delta \phi$")

        titulo_default = rf"{origin_latex}  particles in $(\Delta\eta,\Delta\phi)$"
        ax.set_title(title or titulo_default, loc="center", pad=8)

        ax.grid(True, alpha=0.3)

        if add_watermark:
            watermark(ax)

        if save_as:
            save_figure(fig, save_as)

        plt.show()

def plot_jet_particles_3d(
    ak_array,
    jet_index: int,
    size: int = 30,
    alpha: float = 0.85,
    cmap: str = "bwr",
    figsize=(7, 6),
    title: str | None = None,
    save_as: str | None = None,
    add_watermark: bool = False,
    font_size: int = 15,
    use_tex: bool = False,
) -> None:
    with aplicar_estilo(font_size=font_size, use_tex=use_tex):
        def _get(field):
            return ak.to_numpy(ak_array[field][jet_index]) if field in _lista_campos(ak_array) else None

        px = _get("part_px")
        py = _get("part_py")
        pz = _get("part_pz")

        if any(v is None for v in [px, py, pz]):
            raise ValueError("Faltan campos requeridos: part_px, part_py, part_pz.")

        tipos = _particle_type_labels(ak_array, jet_index)

        valid = np.isfinite(px) & np.isfinite(py) & np.isfinite(pz)
        px, py, pz, tipos = px[valid], py[valid], pz[valid], tipos[valid]

        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")

        norm = matplotlib.colors.Normalize(vmin=float(np.min(pz)), vmax=float(np.max(pz)))
        for tipo in np.unique(tipos):
            sel = (tipos == tipo)
            if not np.any(sel):
                continue
            sc = ax.scatter(
                px[sel], py[sel], pz[sel],
                marker=_shape_map.get(tipo, "x"),
                c=pz[sel], cmap=cmap, norm=norm,
                s=size, alpha=alpha, label=tipo,
            )

        ax.set_xlabel("$p_x$")
        ax.set_ylabel("$p_y$")
        ax.set_zlabel("$p_z$")
        ax.set_title(title or f"Jet #{jet_index}: particles in momentum space", loc="center", pad=8)
        ax.legend(frameon=True, title="type", loc="upper left")

        cbar = fig.colorbar(sc, ax=ax, shrink=0.7)
        cbar.set_label("$p_z$")

        if add_watermark:
            ax.text2D(
                0.75, 0.05, "ANALYSIS IN PROGRESS",
                transform=ax.transAxes,
                ha="center", va="center",
                fontsize=plt.rcParams["axes.titlesize"] + 4,
                alpha=0.12, rotation=25, color="gray",
            )

        if save_as:
            save_figure(fig, save_as)

        plt.show()