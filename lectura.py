# import numpy as np
import pandas as pd
import uproot
from tqdm import tqdm # sirve para ver la linea de carga al cargar los archivos
# import sys
import yaml
import awkward as ak

# Leer archivos de data_.yaml
def read_data_yaml(data_yaml_file):
    with open(data_yaml_file) as f:
        data_yaml = yaml.load(f, Loader=yaml.FullLoader)
    return data_yaml


#Leer archivos root
def read_root_file(path, filename, tree_name):
    file = uproot.open(path + filename)
    tree = file[tree_name]
    return tree


#Se define la función con la que se escalan las variables para transformar unidades.
def scale_df(df, scale):
    for variable in scale:
        df[variable] = df[variable]*scale[variable]
    return df



def read_datasets(lista_nombres, variables, scale, path):
    """
    Lee varios archivos ROOT y concatena los Awkward Arrays resultantes.
    
    Parámetros:
      - lista_nombres: lista (o lista de listas) con los nombres (rutas relativas dentro de ROOT)
      - variables: lista de variables a leer (branch names)
      - scale: (opcional) escalas, no se usa en este ejemplo
      - path: ruta base donde se encuentran los archivos ROOT
      
    Devuelve:
      - Un Awkward Array concatenado con los datos
    """
    arrays_list = []
    # Para cada dataset en la lista
    for nombre_decaimiento in tqdm(lista_nombres, desc="Dataset groups"):
        # En cada grupo se procesan múltiples archivos
        for nombre_decaimiento_especifico in tqdm(nombre_decaimiento, desc="Individual dataset"):
            # Se abre el archivo ROOT y se leen las variables usando Awkward
            datos = uproot.open(f"{path}/{nombre_decaimiento_especifico}")["tree;1"]
            # Usamos library="ak" para obtener un Awkward Array
            ak_array = datos.arrays(variables, library="ak")
            
            # Añadimos campos para identificar el dataset (opcional)
            # Por ejemplo, se agrega un campo "df_name" y "origin"
            # Se utiliza ak.with_field para incorporar nuevos campos
            dataset_name = nombre_decaimiento_especifico.split('/')[-1].split('.')[0]
            ak_array = ak.with_field(ak_array, dataset_name, "df_name")
            origin = dataset_name.split('_')[0]
            ak_array = ak.with_field(ak_array, origin, "origin")
            
            arrays_list.append(ak_array)
            
    
    # Concatenamos todos los Awkward Arrays a lo largo de la dimensión de eventos
    ak_all = ak.concatenate(arrays_list, axis=0)
    return ak_all

######## FUTURE DATASET ##########

import os
from typing import List, Iterable
import numpy as np
import awkward as ak
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
import math

# def _safe_as_array(x):
#     """Convierte una columna Arrow a Awkward, tolerando struct / fixed_size_list."""
#     if isinstance(x, pa.ChunkedArray):
#         arr = x.combine_chunks()
#     else:
#         arr = x
#     return ak.from_arrow(arr)

def _cart_from_ptetaphi(pt, eta, phi):
    # Funciona con ragged
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    return px, py, pz

# def _eta_from_p(px, py, pz, eps=1e-9):
#     p   = np.sqrt(px*px + py*py + pz*pz + eps)
#     num = p + pz
#     den = p - pz
#     num = ak.where(num < eps, eps, num)
#     den = ak.where(den < eps, eps, den)
#     return 0.5 * np.log(num / den)

def _eta_from_p(px, py, pz, eps=1e-9):
    """
    Calcula eta = 0.5 * ln((|p| + pz) / (|p| - pz)) usando solo ufuncs compatibles
    con Awkward, sin convertir a NumPy denso (evita OOM).
    """
    # |p| = sqrt(px^2 + py^2 + pz^2 + eps)
    p = np.sqrt(px*px + py*py + pz*pz + eps)

    num = p + pz
    den = p - pz
    # clamp inferior con ak.where (sin densificar)
    num = ak.where(num < eps, eps, num)
    den = ak.where(den < eps, eps, den)

    return 0.5 * np.log(num / den)

def _phi_from_p(px, py):
    return np.arctan2(py, px)

def _delta_phi(a, b):
    return (a - b + np.pi) % (2*np.pi) - np.pi


def _unpack_p4(p4):
    """
    Devuelve (px, py, pz, E) a partir de:
      - Record/struct con campos (varios alias soportados)
      - Lista/fixed_size_list de longitud 4 (asumimos [px,py,pz,E])
      - También (pt, eta, phi, m|E)
    No convierte a NumPy para evitar OOM.
    """
    fields = ak.fields(p4)
    if fields:
        fset = {f.lower() for f in fields}
        def pick(names):
            for n in names:
                for f in fields:
                    if f.lower() == n:
                        return f
            return None

        # alias cartesianos
        px_f = pick(["px","x"])
        py_f = pick(["py","y"])
        pz_f = pick(["pz","z"])
        e_f  = pick(["e","energy","E".lower(),"t","time","tau"])

        if px_f and py_f and pz_f and e_f:
            return p4[px_f], p4[py_f], p4[pz_f], p4[e_f]

        # sistema (pt,eta,phi,m|E)
        pt_f  = pick(["pt"])
        eta_f = pick(["eta"])
        phi_f = pick(["phi"])
        m_f   = pick(["m","mass"])
        e2_f  = pick(["e","energy","E".lower(),"t","time","tau"])

        if pt_f and eta_f and phi_f:
            px, py, pz = _cart_from_ptetaphi(p4[pt_f], p4[eta_f], p4[phi_f])
            if e2_f:
                E = p4[e2_f]
            elif m_f:
                # p^2 directo en Awkward
                p2 = px*px + py*py + pz*pz
                # E = sqrt(m^2 + p^2), sin to_numpy
                E  = np.sqrt(ak.maximum(p4[m_f]*p4[m_f] + p2, 0.0))
            else:
                # ultrarrelativista si no hay E ni m
                E = np.sqrt(px*px + py*py + pz*pz)
            return px, py, pz, E

        raise ValueError(f"Struct p4 con campos no reconocidos: {set(fields)}")

    # lista/fixed_size_list: esperamos longitud 4 al final
    if ak.num(p4, axis=-1) != 4:
        raise ValueError("Se esperaba p4 con longitud 4 (…,[px,py,pz,E]).")
    px = p4[..., 0]
    py = p4[..., 1]
    pz = p4[..., 2]
    E  = p4[..., 3]
    return px, py, pz, E

# ---- Decay-mode mapping (Fuτure dataset) ----
DM_MAPPING = {
    0: 'OneProng0PiZero',
    1: 'OneProng1PiZero',
    2: 'OneProng2PiZero',
    3: 'OneProng3PiZero',
    4: 'OneProngNPiZero',
    5: 'TwoProng0PiZero',
    6: 'TwoProng1PiZero',
    7: 'TwoProng2PiZero',
    8: 'TwoProng3PiZero',
    9: 'TwoProngNPiZero',
    10: 'ThreeProng0PiZero',
    11: 'ThreeProng1PiZero',
    12: 'ThreeProng2PiZero',
    13: 'ThreeProng3PiZero',
    14: 'ThreeProngNPiZero',
    15: 'RareDecayMode',
}

DM_CANDIDATES = [
    "gen_jet_tau_decaymode",  # nombre estándar en Fuτure
    "gen_jet_tau_dm",
    "tau_decaymode",
    "gen_tau_decaymode",
]



# --- helpers nuevos ligeros ---

def _strings_to_int_safe(arr):
    """
    Intenta castear strings numéricos a int64 sin densificar.
    Si falla, retorna arr tal cual.
    """
    try:
        return ak.values_astype(arr, np.int64)
    except Exception:
        try:
            # fallback: si realmente son strings numéricas simples
            flat = ak.ravel(arr)
            # mapea elemento a elemento sin materializar ragged entero
            conv = [int(x) if isinstance(x, (str, bytes)) and x not in ("", None) else -9999 for x in ak.to_list(flat)]
            conv = ak.unflatten(conv, ak.num(arr, axis=-1))
            return ak.values_astype(conv, np.int64)
        except Exception:
            print("[WARN] No pude castear a int; dejo la columna como está.")
            return arr

def _get_arrow_as_ak(table, colname):
    """lee columna Arrow -> Awkward, tolerando ChunkedArray"""
    import pyarrow as pa
    col = table[colname]
    if isinstance(col, pa.ChunkedArray):
        col = col.combine_chunks()
    return ak.from_arrow(col)

# def read_datasets_parquet_semantic(
#     lista_nombres: Iterable[Iterable[str]],
#     variables: List[str],
#     path: str
# ):
#     """
#     Lector .parquet -> Awkward (estilo JetClass) con cálculo on-demand.

#     Reconoce y/o deriva bajo demanda (según 'variables'):
#       - part_px, part_py, part_pz, part_energy  (desde reco_cand_p4s)
#       - part_deta, part_dphi                    (usa reco_jet_p4s si existe, si no eje=∑constituyentes)
#       - tau_decaymode (int) y tau_decaymode_str (mapeo DM_MAPPING)
#       - passthrough: reco_cand_charge, reco_cand_pdg, reco_cand_dxy/dz y errores
#       - jets/taus p4 desempaquetados:
#           * reco_jet_p4s  -> jet_px/py/pz/E
#           * gen_jet_p4s   -> gen_jet_px/py/pz/E
#           * gen_jet_tau_p4s -> gen_tau_px/py/pz/E
#     Además agrega df_name y origin por archivo.
#     """
#     arrays_list = []
#     want = set(variables or [])

#     # alias: permite pedir con nombres "JetClass" o "Future"
#     alias_map = {
#         # candidates (por partícula)
#         "part_charge": ["reco_cand_charge", "part_charge"],
#         "part_pdg":    ["reco_cand_pdg",    "part_pdg"],
#         "part_dxy":    ["reco_cand_dxy",    "part_dxy"],
#         "part_dz":     ["reco_cand_dz",     "part_dz"],
#         "part_dxy_err":["reco_cand_dxy_err","part_dxy_err"],
#         "part_dz_err": ["reco_cand_dz_err", "part_dz_err"],
#         # decay mode por jet
#         "tau_decaymode":      ["gen_jet_tau_decaymode","gen_jet_tau_dm","tau_decaymode","gen_tau_decaymode"],
#         "tau_decaymode_str":  ["tau_decaymode_str"],  # derivado
#         # vectores jets/taus (salida desempaquetada)
#         "jet_p4":       ["reco_jet_p4s"],       # salida: jet_px/py/pz/E
#         "gen_jet_p4":   ["gen_jet_p4s"],        # salida: gen_jet_px/py/pz/E
#         "gen_tau_p4":   ["gen_jet_tau_p4s"],    # salida: gen_tau_px/py/pz/E
#     }

#     # Normaliza a listas por si vienen dict_values
#     grupos = [list(g) for g in lista_nombres]

#     for grupo in tqdm(grupos, desc="Dataset groups"):
#         for nombre_archivo in tqdm(grupo, desc="Individual dataset"):
#             ruta = os.path.join(path, nombre_archivo)
#             try:
#                 table = pq.read_table(ruta)
#             except Exception as e:
#                 print(f"[WARN] No se pudo leer {ruta}: {e}")
#                 continue

#             cols = set(table.column_names)
#             out  = {}

#             # ---------- Constituents p4 -> part_* ----------
#             need_part_kin = any(k in want for k in ("part_px","part_py","part_pz","part_energy","part_deta","part_dphi"))
#             if need_part_kin:
#                 if "reco_cand_p4s" not in cols:
#                     raise KeyError(f"{ruta} no tiene 'reco_cand_p4s' y pediste part_*.")
#                 cand_p4 = _get_arrow_as_ak(table, "reco_cand_p4s")
#                 px, py, pz, E = _unpack_p4(cand_p4)
#                 if "part_px"      in want: out["part_px"] = px
#                 if "part_py"      in want: out["part_py"] = py
#                 if "part_pz"      in want: out["part_pz"] = pz
#                 if "part_energy"  in want: out["part_energy"] = E

#                 # --- dη y dφ ---
#                 if ("part_deta" in want) or ("part_dphi" in want):
#                     # eje del jet: reco_jet_p4s si existe y lo pides, si no, ∑constituyentes
#                     if "reco_jet_p4s" in cols:
#                         jpx, jpy, jpz, _ = _unpack_p4(_get_arrow_as_ak(table, "reco_jet_p4s"))
#                         if ak.num(jpx, axis=-1) == 1:
#                             jpx, jpy, jpz = jpx[...,0], jpy[...,0], jpz[...,0]
#                     else:
#                         jpx = ak.sum(px, axis=-1)
#                         jpy = ak.sum(py, axis=-1)
#                         jpz = ak.sum(pz, axis=-1)

#                     peta = _eta_from_p(px, py, pz)
#                     pphi = _phi_from_p(px, py)
#                     jeta = _eta_from_p(jpx, jpy, jpz)
#                     jphi = _phi_from_p(jpx, jpy)

#                     jeta_b, peta_b = ak.broadcast_arrays(jeta, peta)
#                     jphi_b, pphi_b = ak.broadcast_arrays(jphi, pphi)

#                     if "part_deta" in want:
#                         out["part_deta"] = peta_b - jeta_b
#                     if "part_dphi" in want:
#                         out["part_dphi"] = _delta_phi(pphi_b, jphi_b)

#             # ---------- Passthrough / alias de candidates ----------
#             for logical, candidates in alias_map.items():
#                 if logical.startswith("part_"):  # solo los de candidates
#                     if logical in want or any(c in want for c in candidates):
#                         src = next((c for c in candidates if c in cols), None)
#                         if src is not None:
#                             arr = _get_arrow_as_ak(table, src)
#                             # pdg podría venir string → intenta castear
#                             if logical in ("part_pdg",) or src.endswith("_pdg"):
#                                 arr = _strings_to_int_safe(arr)
#                             # salida con nombre "part_*"
#                             out[logical] = arr

#             # ---------- Jets/taus p4 desempaquetados ----------
#             # reco jet
#             if ("reco_jet_p4s" in cols) and (("reco_jet_p4s" in want) or ("jet_p4" in want)):
#                 jpx, jpy, jpz, jE = _unpack_p4(_get_arrow_as_ak(table, "reco_jet_p4s"))
#                 if ak.num(jpx, axis=-1) == 1:
#                     jpx, jpy, jpz, jE = jpx[...,0], jpy[...,0], jpz[...,0], jE[...,0]
#                 out["jet_px"], out["jet_py"], out["jet_pz"], out["jet_E"] = jpx, jpy, jpz, jE

#             # gen jet
#             if ("gen_jet_p4s" in cols) and (("gen_jet_p4s" in want) or ("gen_jet_p4" in want)):
#                 gpx, gpy, gpz, gE = _unpack_p4(_get_arrow_as_ak(table, "gen_jet_p4s"))
#                 if ak.num(gpx, axis=-1) == 1:
#                     gpx, gpy, gpz, gE = gpx[...,0], gpy[...,0], gpz[...,0], gE[...,0]
#                 out["gen_jet_px"], out["gen_jet_py"], out["gen_jet_pz"], out["gen_jet_E"] = gpx, gpy, gpz, gE

#             # gen tau (asociado al jet)
#             if ("gen_jet_tau_p4s" in cols) and (("gen_jet_tau_p4s" in want) or ("gen_tau_p4" in want)):
#                 tx, ty, tz, tE = _unpack_p4(_get_arrow_as_ak(table, "gen_jet_tau_p4s"))
#                 if ak.num(tx, axis=-1) == 1:
#                     tx, ty, tz, tE = tx[...,0], ty[...,0], tz[...,0], tE[...,0]
#                 out["gen_tau_px"], out["gen_tau_py"], out["gen_tau_pz"], out["gen_tau_E"] = tx, ty, tz, tE

#             # ---------- Decay mode ----------
#             if ("tau_decaymode" in want) or ("tau_decaymode_str" in want):
#                 dm_col = next((c for c in alias_map["tau_decaymode"] if c in cols), None)
#                 if dm_col is not None:
#                     dm_raw = _get_arrow_as_ak(table, dm_col)
#                     dm_raw = ak.values_astype(dm_raw, np.int64)
#                     out["tau_decaymode"] = dm_raw
#                     if "tau_decaymode_str" in want:
#                         codes = np.asarray(ak.to_numpy(dm_raw))
#                         names = np.empty_like(codes, dtype=object)
#                         for k, v in DM_MAPPING.items():
#                             names[codes == k] = v
#                         names[(codes < 0) | (codes > 15)] = "Unknown"
#                         out["tau_decaymode_str"] = ak.Array(names)
#                 else:
#                     print(f"[WARN] No encontré columna de decay-mode en {ruta}. Busqué: {alias_map['tau_decaymode']}")

#             # ---------- Construcción del record con solo lo pedido ----------
#             # Si pediste explícitamente algún reco_cand_* y también part_*, ya añadimos part_* arriba.
#             # Para pasar columnas crudas tal cual (si las pediste por nombre exacto):
#             passthrough_cols = [
#                 "reco_cand_charge","reco_cand_pdg",
#                 "reco_cand_dxy","reco_cand_dz","reco_cand_dxy_err","reco_cand_dz_err",
#                 "reco_cand_p4s","reco_jet_p4s","gen_jet_p4s","gen_jet_tau_p4s",
#                 "gen_jet_tau_decaymode"
#             ]
#             for cname in passthrough_cols:
#                 if cname in want and cname in cols and cname not in out:
#                     out[cname] = _get_arrow_as_ak(table, cname)

#             # Crea el record
#             ak_array = ak.zip(out, depth_limit=1)

#             # df_name y origin
#             dataset_name = os.path.basename(nombre_archivo).split('.')[0]
#             ak_array = ak.with_field(ak_array, dataset_name, "df_name")
#             origin = dataset_name.split('_')[0]
#             ak_array = ak.with_field(ak_array, origin, "origin")

#             arrays_list.append(ak_array)

#     if not arrays_list:
#         raise RuntimeError("No se construyó ningún array. ¿Rutas/columnas correctas?")

#     return ak.concatenate(arrays_list, axis=0)



def read_datasets_parquet_semantic(
    lista_nombres,
    variables,
    path,
    *,
    keep_raw_p4: bool = False,      # Si True, también devuelve reco_jet_p4s / gen_*_p4s (raw)
    add_df_name: bool = True,
    add_origin: bool = True,
):
    """
    Lector .parquet -> Awkward (estilo JetClass/Future) con normalización de nombres para *training*:
      - Reglas de salida (canónicas, sin duplicados):
          part_px, part_py, part_pz, part_energy, part_deta, part_dphi,
          part_charge, part_pdg, part_dxy, part_dz, part_dxy_err, part_dz_err,
          jet_pt, jet_eta, jet_phi, jet_energy,
          gen_jet_tau_decaymode, tau_decaymode_str (opcional),
          df_name, origin.
      - Si pides `reco_cand_*`, lo devuelve renombrado como `part_*` y **NO** incluye el original.
      - Si pides `reco_jet_p4s`, genera `jet_pt,jet_eta,jet_phi,jet_energy` y **NO** incluye el original
        (a menos que `keep_raw_p4=True`).
    """
    # --- 1) Canonicalización de pedidos ---
    req = set(variables or [])

    # Queremos exponer SIEMPRE nombres canónicos abajo:
    # - part_* (por constituyente)
    # - jet_*  (reco jet, escalar por jet)
    # - gen_jet_tau_decaymode (int)
    # - tau_decaymode_str (opcional)
    canonical_want = set()

    # Kinemática por partícula
    for k in ("part_px","part_py","part_pz","part_energy","part_deta","part_dphi"):
        if (k in req) or ("reco_cand_p4s" in req):  # pedir p4s implica derivar part_*
            canonical_want.add(k)

    # Alias de candidates → part_*
    cand_pairs = [
        ("part_charge",   {"reco_cand_charge","part_charge"}),
        ("part_pdg",      {"reco_cand_pdg","part_pdg"}),
        ("part_dxy",      {"reco_cand_dxy","part_dxy"}),
        ("part_dz",       {"reco_cand_dz","part_dz"}),
        ("part_dxy_err",  {"reco_cand_dxy_err","part_dxy_err"}),
        ("part_dz_err",   {"reco_cand_dz_err","part_dz_err"}),
    ]
    for logical, aliases in cand_pairs:
        if (logical in req) or (len(req & aliases) > 0):
            canonical_want.add(logical)

    # Jet kinematics (salida escalar por jet)
    for k in ("jet_pt","jet_eta","jet_phi","jet_energy"):
        if (k in req) or ("reco_jet_p4s" in req):
            canonical_want.add(k)

    # Decay mode (int) y string opcional
    if ("gen_jet_tau_decaymode" in req) or ("tau_decaymode" in req):
        canonical_want.add("gen_jet_tau_decaymode")
    if "tau_decaymode_str" in req:
        canonical_want.add("tau_decaymode_str")

    # Siempre añadimos df_name y origin (útiles para tracking)
    if add_df_name:
        canonical_want.add("df_name")
    if add_origin:
        canonical_want.add("origin")

    arrays_list = []
    grupos = [list(g) for g in lista_nombres]

    for grupo in tqdm(grupos, desc="Dataset groups"):
        for nombre_archivo in tqdm(grupo, desc="Individual dataset"):
            ruta = os.path.join(path, nombre_archivo)
            try:
                table = pq.read_table(ruta)
            except Exception as e:
                print(f"[WARN] No se pudo leer {ruta}: {e}")
                continue

            cols = set(table.column_names)
            out  = {}

            # ---------- 2) part_* desde reco_cand_p4s ----------
            need_part_kin = any(k in canonical_want for k in ("part_px","part_py","part_pz","part_energy","part_deta","part_dphi"))
            if need_part_kin:
                if "reco_cand_p4s" not in cols:
                    raise KeyError(f"{ruta} no tiene 'reco_cand_p4s' y pediste part_*.")
                cand_p4 = _get_arrow_as_ak(table, "reco_cand_p4s")
                px, py, pz, E = _unpack_p4(cand_p4)

                if "part_px"     in canonical_want: out["part_px"] = px
                if "part_py"     in canonical_want: out["part_py"] = py
                if "part_pz"     in canonical_want: out["part_pz"] = pz
                if "part_energy" in canonical_want: out["part_energy"] = E

                if ("part_deta" in canonical_want) or ("part_dphi" in canonical_want):
                    # eje del jet: si tenemos reco_jet_p4s, úsalo; si no, ∑ constituyentes
                    if "reco_jet_p4s" in cols:
                        jpx, jpy, jpz, jE = _unpack_p4(_get_arrow_as_ak(table, "reco_jet_p4s"))
                        if ak.num(jpx, axis=-1) == 1:
                            jpx, jpy, jpz, jE = jpx[...,0], jpy[...,0], jpz[...,0], jE[...,0]
                    else:
                        jpx = ak.sum(px, axis=-1)
                        jpy = ak.sum(py, axis=-1)
                        jpz = ak.sum(pz, axis=-1)

                    peta = _eta_from_p(px, py, pz)
                    pphi = _phi_from_p(px, py)
                    jeta = _eta_from_p(jpx, jpy, jpz)
                    jphi = _phi_from_p(jpx, jpy)

                    jeta_b, peta_b = ak.broadcast_arrays(jeta, peta)
                    jphi_b, pphi_b = ak.broadcast_arrays(jphi, pphi)

                    if "part_deta" in canonical_want:
                        out["part_deta"] = peta_b - jeta_b
                    if "part_dphi" in canonical_want:
                        out["part_dphi"] = _delta_phi(pphi_b, jphi_b)

            # ---------- 3) Alias candidatos → part_* (sin duplicados) ----------
            def _pick_first(_cands):
                return next((c for c in _cands if c in cols), None)

            if "part_charge" in canonical_want:
                src = _pick_first(["reco_cand_charge","part_charge"])
                if src is None:
                    raise KeyError(f"{ruta}: no encontré 'reco_cand_charge' ni 'part_charge'")
                out["part_charge"] = _get_arrow_as_ak(table, src)

            if "part_pdg" in canonical_want:
                src = _pick_first(["reco_cand_pdg","part_pdg"])
                if src is None:
                    raise KeyError(f"{ruta}: no encontré 'reco_cand_pdg' ni 'part_pdg'")
                arr = _get_arrow_as_ak(table, src)
                out["part_pdg"] = _strings_to_int_safe(arr)

            for logical, candidates in {
                "part_dxy": ["reco_cand_dxy","part_dxy"],
                "part_dz":  ["reco_cand_dz","part_dz"],
                "part_dxy_err": ["reco_cand_dxy_err","part_dxy_err"],
                "part_dz_err":  ["reco_cand_dz_err","part_dz_err"],
            }.items():
                if logical in canonical_want:
                    src = _pick_first(candidates)
                    if src is None:
                        raise KeyError(f"{ruta}: no encontré ninguna de {candidates}")
                    out[logical] = _get_arrow_as_ak(table, src)

            # ---------- 4) Jet kinematics → jet_pt, jet_eta, jet_phi, jet_energy ----------
            need_jet = any(k in canonical_want for k in ("jet_pt","jet_eta","jet_phi","jet_energy"))
            if need_jet:
                if "reco_jet_p4s" not in cols:
                    raise KeyError(f"{ruta} no tiene 'reco_jet_p4s' y pediste jet_*.")
                jpx, jpy, jpz, jE = _unpack_p4(_get_arrow_as_ak(table, "reco_jet_p4s"))
                # Si vienen como longitud 1 por jet, aplana esa última dim
                if ak.num(jpx, axis=-1) == 1:
                    jpx, jpy, jpz, jE = jpx[...,0], jpy[...,0], jpz[...,0], jE[...,0]

                # pt, eta, phi, energy
                jpt  = np.sqrt(jpx*jpx + jpy*jpy)
                jeta = _eta_from_p(jpx, jpy, jpz)
                jphi = _phi_from_p(jpx, jpy)
                if "jet_pt"      in canonical_want: out["jet_pt"] = jpt
                if "jet_eta"     in canonical_want: out["jet_eta"] = jeta
                if "jet_phi"     in canonical_want: out["jet_phi"] = jphi
                if "jet_energy"  in canonical_want: out["jet_energy"] = jE

                if keep_raw_p4 and ("reco_jet_p4s" in cols):
                    out["reco_jet_p4s"] = _get_arrow_as_ak(table, "reco_jet_p4s")

            # ---------- 5) gen_jet_tau_decaymode (y opcional string) ----------
            if ("gen_jet_tau_decaymode" in canonical_want) or ("tau_decaymode_str" in canonical_want):
                dm_src = _pick_first(["gen_jet_tau_decaymode","gen_jet_tau_dm","tau_decaymode","gen_tau_decaymode"])
                if dm_src is None:
                    print(f"[WARN] No encontré columna de decay-mode en {ruta}. Busqué variantes estándar.")
                else:
                    dm_raw = ak.values_astype(_get_arrow_as_ak(table, dm_src), np.int64)
                    # Exponer bajo nombre solicitado "gen_jet_tau_decaymode"
                    if "gen_jet_tau_decaymode" in canonical_want:
                        out["gen_jet_tau_decaymode"] = dm_raw
                    if "tau_decaymode_str" in canonical_want:
                        dmn = ak.to_numpy(dm_raw)
                        names = np.empty_like(dmn, dtype=object)
                        for k, v in DM_MAPPING.items():
                            names[dmn == k] = v
                        names[(dmn < 0) | (dmn > 15)] = "Unknown"
                        out["tau_decaymode_str"] = ak.Array(names)

            # ---------- 6) df_name / origin ----------
            ak_array = ak.zip(out, depth_limit=1)

            if add_df_name:
                dataset_name = os.path.basename(nombre_archivo).split('.')[0]
                ak_array = ak.with_field(ak_array, dataset_name, "df_name")
            if add_origin:
                dataset_name = os.path.basename(nombre_archivo).split('.')[0]
                origin = dataset_name.split('_')[0]
                ak_array = ak.with_field(ak_array, origin, "origin")

            arrays_list.append(ak_array)

    if not arrays_list:
        raise RuntimeError("No se construyó ningún array. ¿Rutas/columnas correctas?")

    # Concatenación final (sin duplicados por nombre)
    out_all = ak.concatenate(arrays_list, axis=0)

    # Filtro final: deja únicamente las columnas canónicas solicitadas + df_name/origin (si están)
    final_fields = [f for f in ["part_px","part_py","part_pz","part_energy",
                                "part_deta","part_dphi",
                                "part_charge","part_pdg","part_dxy","part_dz","part_dxy_err","part_dz_err",
                                "jet_pt","jet_eta","jet_phi","jet_energy",
                                "gen_jet_tau_decaymode","tau_decaymode_str",
                                "df_name","origin"]
                    if (f in ak.fields(out_all))]

    return ak.zip({k: out_all[k] for k in final_fields}, depth_limit=1)