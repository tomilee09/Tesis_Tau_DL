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

# # crea una lista con todos los datasets introducidos en datasets
# def read_datasets(lista_nombres, variables, scale, path):
#     df_all = pd.DataFrame()
#     df_all_decaimiento = pd.DataFrame()
    
#     for nombre_decaimiento in tqdm(lista_nombres):

#         # se leen los df's introducidos en datasets
#         for nombre_decaimiento_especifico in tqdm(nombre_decaimiento): 
#             datos = read_root_file(path, nombre_decaimiento_especifico, "tree;1")
#             df_data = datos.arrays(variables, library="pd")
#             # df_data = scale_df(df_data, scale)

#             # guardo el nombre del dataset 
#             nombre = nombre_decaimiento_especifico.split('/', 1)[1] # elimino lo de despues del punto
#             nombre = nombre.split('.', 1)[0] # elimino lo de antes del punto
#             df_data.columns.name = nombre # le doy el nombre al dataframe
#             print(nombre)

#             # añado llaves para diferenciar los dataframes
#             df_data["df_name"] = nombre
#             df_all_decaimiento = pd.concat([df_all_decaimiento, df_data], axis=0)
        
#         nombre = nombre.split('_', 1)[0] # elimino lo de antes del punto
#         df_data["origin"] = nombre #[:,-9:]

#         # se guarda el df en la lista
#         # df_all_VBF = pd.concat([df_all_VBF, df_data], axis=0)
#         df_all = pd.concat([df_all, df_data], axis=0)
        
#         df_all_decaimiento = pd.DataFrame()
    
#     # df_all = pd.concat([df_all_VBF, df_all_ggF], axis=0)
#     df_all.set_index(['origin', 'df_name'], inplace=True)
#     return df_all

# crea una lista con todos los datasets introducidos en datasets
# def read_datasets(lista_nombres, variables, scale, path):
#     df_all = pd.DataFrame()
#     df_list = []
    
#     for nombre_decaimiento in tqdm(lista_nombres):
#         print(nombre_decaimiento)

#         # se leen los df's introducidos en datasets
#         for nombre_decaimiento_especifico in tqdm(nombre_decaimiento): 
#             datos = read_root_file(path, nombre_decaimiento_especifico, "tree;1")
#             df_data = datos.arrays(variables, library="pd")
#             # df_data = scale_df(df_data, scale)

#             # guardo el nombre del dataset 
#             nombre = nombre_decaimiento_especifico.split('/', 1)[1] # elimino lo de despues del punto
#             nombre = nombre.split('.', 1)[0] # elimino lo de antes del punto
#             df_data.columns.name = nombre # le doy el nombre al dataframe
#             print(nombre)

#             # añado llaves para diferenciar los dataframes
#             df_data["df_name"] = nombre
#             # df_all_decaimiento = pd.concat([df_all_decaimiento, df_data], axis=0)
        
#         nombre = nombre.split('_', 1)[0] # elimino lo de antes del punto
#         df_data["origin"] = nombre #[:,-9:]

#         # se guarda el df en la lista
#         df_list.append(df_data)
    
#     # Se concatenan todas las listas
#     df_all = pd.concat(df_list, axis=0)
#     df_all.reset_index(drop=True, inplace=True)
    
#     return df_all


# def read_datasets(lista_nombres, variables, scale, path):
#     """
#     Lee varios archivos ROOT y concatena los Awkward Arrays resultantes.
    
#     Parámetros:
#       - lista_nombres: lista (o lista de listas) con los nombres (rutas relativas dentro de ROOT)
#       - variables: lista de variables a leer (branch names)
#       - scale: (opcional) escalas, no se usa en este ejemplo
#       - path: ruta base donde se encuentran los archivos ROOT
      
#     Devuelve:
#       - Un Awkward Array concatenado con los datos
#     """
#     arrays_list = []
#     # Para cada dataset en la lista
#     for nombre_decaimiento in tqdm(lista_nombres, desc="Dataset groups"):
#         # En cada grupo se procesan múltiples archivos
#         for nombre_decaimiento_especifico in tqdm(nombre_decaimiento, desc="Individual dataset"):
#             # Se abre el archivo ROOT y se leen las variables usando Awkward
#             datos = uproot.open(f"{path}/{nombre_decaimiento_especifico}")["tree;1"]
#             # Usamos library="ak" para obtener un Awkward Array
#             ak_array = datos.arrays(variables, library="ak")
            
#             # Añadimos campos para identificar el dataset (opcional)
#             # Por ejemplo, se agrega un campo "df_name" y "origin"
#             # Se utiliza ak.with_field para incorporar nuevos campos
#             dataset_name = nombre_decaimiento_especifico.split('/')[-1].split('.')[0]
#             ak_array = ak.with_field(ak_array, dataset_name, "df_name")
#             origin = dataset_name.split('_')[0]
#             ak_array = ak.with_field(ak_array, origin, "origin")
            
#             arrays_list.append(ak_array)
    
#     # Concatenamos todos los Awkward Arrays a lo largo de la dimensión de eventos
#     ak_all = ak.concatenate(arrays_list, axis=0)
#     return ak_all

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

# def read_datasets_parquet(lista_nombres, variables, scale, path):
#     """
#     Lee varios archivos PARQUET y concatena los Awkward Arrays resultantes.

#     Parámetros:
#       - lista_nombres: puede ser lista de:
#           * strings (ruta de archivo)
#           * listas/tuplas/sets de strings
#           * dict o dict_values (p.ej. lo que viene de YAML .values())
#         También se acepta lista de listas para agrupar.
#       - variables: lista de columnas a leer (si alguna no existe, se omite con aviso)
#       - scale: (compat) no usado
#       - path: ruta base donde se encuentran los .parquet

#     Devuelve:
#       - Awkward Array concatenado
#     """
#     import os
#     from tqdm import tqdm
#     import pyarrow.parquet as pq
#     import awkward as ak

#     # --- Normalizador: convierte lista_nombres en List[List[str]] ---
#     def _coerce_groups(obj):
#         grupos = []
#         for g in obj:
#             # dict -> valores
#             if isinstance(g, dict):
#                 items = list(g.values())
#             # dict_values / otros iterables que no sean str
#             elif hasattr(g, "__iter__") and not isinstance(g, (str, bytes, os.PathLike)):
#                 items = list(g)  # list, tuple, set, dict_values, generator, etc.
#             else:
#                 # string suelto
#                 items = [g]
#             # filtra y fuerza a str
#             items = [str(x) for x in items if x is not None]
#             grupos.append(items)
#         return grupos

#     # Si te pasan una lista plana de strings, _coerce_groups ya lo maneja bien.
#     grupos = _coerce_groups(lista_nombres)

#     arrays_list = []
#     for grupo in tqdm(grupos, desc="Dataset groups"):
#         for nombre_archivo in tqdm(grupo, desc="Individual dataset"):
#             ruta = os.path.join(path, nombre_archivo)

#             # Leer schema para validar columnas
#             try:
#                 schema = pq.read_schema(ruta)
#                 disponibles = set(schema.names)
#             except Exception as e:
#                 print(f"⚠️ No se pudo leer el schema de {ruta}: {e}")
#                 continue

#             if not variables:
#                 columnas_a_leer = None
#             else:
#                 columnas_a_leer = [v for v in variables if v in disponibles]
#                 faltantes = [v for v in variables if v not in disponibles]
#                 if faltantes:
#                     print(f"⚠️ En {nombre_archivo} faltan columnas: {faltantes} (se omiten)")

#             # Leer datos
#             try:
#                 table = pq.read_table(ruta, columns=columnas_a_leer)
#             except Exception as e:
#                 print(f"⚠️ Error leyendo {ruta}: {e}")
#                 continue

#             # Arrow -> Awkward
#             ak_array = ak.from_arrow(table)

#             # Campos auxiliares
#             dataset_name = os.path.basename(nombre_archivo).split('.')[0]
#             ak_array = ak.with_field(ak_array, dataset_name, "df_name")
#             origin = dataset_name.split('_')[0]
#             ak_array = ak.with_field(ak_array, origin, "origin")

#             arrays_list.append(ak_array)

#     if len(arrays_list) == 0:
#         print("⚠️ No se agregaron datasets válidos desde los .parquet.")
#         return ak.Array([])

#     ak_all = ak.concatenate(arrays_list, axis=0)
#     return ak_all


import os
from typing import List, Iterable
import numpy as np
import awkward as ak
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
import math

# # Reutiliza tu helper para Δφ
# def _delta_phi(a, b):
#     return (a - b + math.pi) % (2*math.pi) - math.pi

def _safe_as_array(x):
    """Convierte una columna Arrow a Awkward, tolerando struct / fixed_size_list."""
    if isinstance(x, pa.ChunkedArray):
        arr = x.combine_chunks()
    else:
        arr = x
    return ak.from_arrow(arr)

# def _unpack_p4(p4):
#     """
#     p4: ak.Array con forma [..., 4] o struct con campos (px,py,pz,E) / (E,px,py,pz).
#     Devuelve px, py, pz, E (ak.Arrays) con mismas dimensiones iniciales.
#     """
#     # Caso struct
#     if ak.type(p4).type == "struct":
#         fields = set(ak.fields(p4))
#         # Soporta (px,py,pz,E) o (E,px,py,pz)
#         if {"px","py","pz","E"}.issubset(fields):
#             px = p4["px"]; py = p4["py"]; pz = p4["pz"]; E = p4["E"]
#         elif {"E","px","py","pz"}.issubset(fields):
#             px = p4["px"]; py = p4["py"]; pz = p4["pz"]; E = p4["E"]
#         else:
#             raise ValueError(f"Struct p4 con campos inesperados: {ak.fields(p4)}")
#     else:
#         # Caso lista/fixed_size_list [..., 4]
#         if ak.num(p4, axis=-1) != 4:
#             raise ValueError("Se esperaba longitud 4 en el último eje del p4.")
#         # Asumimos orden (px, py, pz, E) por defecto
#         px, py, pz, E = p4[..., 0], p4[..., 1], p4[..., 2], p4[..., 3]
#     return px, py, pz, E

# def _eta_from_p(px, py, pz, eps=1e-9):
#     # pseudorapidez: 0.5 * ln((p + pz)/(p - pz)), con p = sqrt(px^2+py^2+pz^2)
#     p = np.sqrt(ak.to_numpy(px)**2 + ak.to_numpy(py)**2 + ak.to_numpy(pz)**2 + eps)
#     num = np.clip(p + ak.to_numpy(pz), eps, None)
#     den = np.clip(p - ak.to_numpy(pz), eps, None)
#     eta = 0.5 * np.log(num / den)
#     return ak.Array(eta)

# def _phi_from_p(px, py):
#     return ak.Array(np.arctan2(ak.to_numpy(py), ak.to_numpy(px)))

import numpy as np
import awkward as ak
import math

def _delta_phi(a, b):
    return (a - b + math.pi) % (2*math.pi) - math.pi

def _phi_from_p(px, py):
    return ak.Array(np.arctan2(ak.to_numpy(py), ak.to_numpy(px)))

def _eta_from_p(px, py, pz, eps=1e-9):
    p = np.sqrt(ak.to_numpy(px)**2 + ak.to_numpy(py)**2 + ak.to_numpy(pz)**2 + eps)
    num = np.clip(p + ak.to_numpy(pz), eps, None)
    den = np.clip(p - ak.to_numpy(pz), eps, None)
    eta = 0.5 * np.log(num / den)
    return ak.Array(eta)

def _pt_from_p(px, py):
    return ak.Array(np.sqrt(ak.to_numpy(px)**2 + ak.to_numpy(py)**2))

# def _cart_from_ptetaphi(pt, eta, phi):
#     px = ak.Array(ak.to_numpy(pt) * np.cos(ak.to_numpy(phi)))
#     py = ak.Array(ak.to_numpy(pt) * np.sin(ak.to_numpy(phi)))
#     pz = ak.Array(ak.to_numpy(pt) * np.sinh(ak.to_numpy(eta)))
#     return px, py, pz

def _cart_from_ptetaphi(pt, eta, phi):
    px = ak.Array(ak.to_numpy(pt) * np.cos(ak.to_numpy(phi)))
    py = ak.Array(ak.to_numpy(pt) * np.sin(ak.to_numpy(phi)))
    pz = ak.Array(ak.to_numpy(pt) * np.sinh(ak.to_numpy(eta)))
    return px, py, pz

# def _unpack_p4(p4):
#     """
#     Devuelve (px, py, pz, E) a partir de:
#       - Record/struct con campos: (px,py,pz,E) o (x,y,z,t)
#       - Record con (pt,eta,phi,m) -> convierte a cartesiano y calcula E = sqrt(p^2 + m^2)
#       - Record con (pt,eta,phi,E) -> convierte a cartesiano, deja E
#       - Lista/fixed_size_list de longitud 4 (asumimos orden [px,py,pz,E])
#     """
#     fields = set(ak.fields(p4))

#     if fields:
#         # Casos cartesianos explícitos
#         if {"px","py","pz","E"}.issubset(fields):
#             return p4["px"], p4["py"], p4["pz"], p4["E"]
#         if {"x","y","z","t"}.issubset(fields):
#             return p4["x"], p4["y"], p4["z"], p4["t"]

#         # Casos (pt, eta, phi, m/E)
#         if {"pt","eta","phi"}.issubset(fields):
#             pt  = p4["pt"]
#             eta = p4["eta"]
#             phi = p4["phi"]
#             px, py, pz = _cart_from_ptetaphi(pt, eta, phi)

#             if "E" in fields:
#                 E = p4["E"]
#             elif "m" in fields or "mass" in fields:
#                 m = p4["m"] if "m" in fields else p4["mass"]
#                 p2 = ak.Array(ak.to_numpy(px)**2 + ak.to_numpy(py)**2 + ak.to_numpy(pz)**2)
#                 E = ak.Array(np.sqrt(np.maximum(ak.to_numpy(m)**2 + ak.to_numpy(p2), 0.0)))
#             else:
#                 # Si no hay E ni m, asumimos masa ~ 0 (ultrarelativista): E ~ |p|
#                 p = ak.Array(np.sqrt(ak.to_numpy(px)**2 + ak.to_numpy(py)**2 + ak.to_numpy(pz)**2))
#                 E = p
#             return px, py, pz, E

#         raise ValueError(f"Struct p4 con campos no reconocidos: {fields}")

#     # Lista/fixed_size_list: esperamos longitud 4 al final
#     if ak.num(p4, axis=-1) != 4:
#         raise ValueError("Se esperaba p4 con longitud 4 en el último eje (p.ej. [px,py,pz,E]).")
#     px = p4[..., 0]
#     py = p4[..., 1]
#     pz = p4[..., 2]
#     E  = p4[..., 3]
#     return px, py, pz, E

def _unpack_p4(p4):
    """
    Devuelve (px, py, pz, E) a partir de:
      - Record/struct con campos (varios alias soportados)
      - Lista/fixed_size_list de longitud 4 (asumimos [px,py,pz,E])
    Alias soportados:
      * px: {'px','x'}
      * py: {'py','y'}
      * pz: {'pz','z'}
      * E : {'E','e','energy','t','time','tau'}
      * sistema (pt,eta,phi,m|E)
    """
    # ¿Tiene campos?
    fields = ak.fields(p4)
    if fields:
        # case-insensitive
        fset = {f.lower() for f in fields}
        # helpers para mapear alias -> nombre real
        def pick(names):
            # devuelve el primer nombre presente (respetando mayúsculas del record original)
            for n in names:
                for f in fields:
                    if f.lower() == n:
                        return f
            return None

        # Alias cartesianos
        px_f = pick(["px","x"])
        py_f = pick(["py","y"])
        pz_f = pick(["pz","z"])
        e_f  = pick(["e","energy","E".lower(),"t","time","tau"])  # incluye 'tau' como alias de energía/tiempo

        # Si tenemos px,py,pz y E/t/energy/tau → directo
        if px_f and py_f and pz_f and e_f:
            return p4[px_f], p4[py_f], p4[pz_f], p4[e_f]

        # Sistema (pt,eta,phi, m|E)
        pt_f  = pick(["pt"])
        eta_f = pick(["eta"])
        phi_f = pick(["phi"])
        m_f   = pick(["m","mass"])
        e2_f  = pick(["e","energy","E".lower(),"t","time","tau"])  # por si viene E en este sistema

        if pt_f and eta_f and phi_f:
            px, py, pz = _cart_from_ptetaphi(p4[pt_f], p4[eta_f], p4[phi_f])
            if e2_f:
                E = p4[e2_f]
            elif m_f:
                p2 = ak.Array(ak.to_numpy(px)**2 + ak.to_numpy(py)**2 + ak.to_numpy(pz)**2)
                E  = ak.Array(np.sqrt(np.maximum(ak.to_numpy(p4[m_f])**2 + ak.to_numpy(p2), 0.0)))
            else:
                # ultrarrelativista si no hay E ni m
                E = ak.Array(np.sqrt(ak.to_numpy(px)**2 + ak.to_numpy(py)**2 + ak.to_numpy(pz)**2))
            return px, py, pz, E

        # Si llegamos aquí, es un struct pero con campos no previstos
        raise ValueError(f"Struct p4 con campos no reconocidos: {set(fields)}")

    # Si no tiene campos, asumimos lista/fixed_size_list con 4 componentes
    if ak.num(p4, axis=-1) != 4:
        raise ValueError("Se esperaba p4 con longitud 4 en el último eje (p.ej. [px,py,pz,E]).")
    px = p4[..., 0]
    py = p4[..., 1]
    pz = p4[..., 2]
    E  = p4[..., 3]
    return px, py, pz, E

def read_datasets_parquet_semantic(
    lista_nombres: Iterable[Iterable[str]],
    variables: List[str],
    path: str
):
    """
    Lector .parquet -> Awkward (estilo JetClass) con cálculo on-demand.

    Args:
      - lista_nombres: lista de listas con rutas relativas .parquet (como en tu YAML)
      - variables: lista de variables deseadas (p.ej. ['part_px','part_py','part_pz','part_energy','part_deta','part_dphi'])
      - path: carpeta base

    Reconoce columnas del Fuτure dataset:
      - 'reco_cand_p4s': lista de 4-vectores por jet (candidatos PF)
      - 'reco_jet_p4s' : 4-vector del jet

    Deriva automáticamente:
      - part_px, part_py, part_pz, part_energy desde reco_cand_p4s
      - part_deta, part_dphi usando el eje del jet (reco_jet_p4s)

    Añade:
      - 'df_name' y 'origin' por archivo.
    """
    arrays_list = []

    # Normaliza a listas por si vienen como dict_values
    grupos = [list(g) for g in lista_nombres]

    for grupo in tqdm(grupos, desc="Dataset groups"):
        for nombre_archivo in tqdm(grupo, desc="Individual dataset"):
            ruta = os.path.join(path, nombre_archivo)

            # Lee metadata / columnas
            try:
                table = pq.read_table(ruta)
            except Exception as e:
                print(f"[WARN] No se pudo leer {ruta}: {e}")
                continue

            cols = set(table.column_names)

            # Carga columnas crudas necesarias
            cand_p4 = None
            jet_p4  = None

            if "reco_cand_p4s" in cols:
                cand_p4 = _safe_as_array(table["reco_cand_p4s"])  # [njet, npart, 4] o struct
            else:
                raise KeyError(f"El archivo {ruta} no contiene 'reco_cand_p4s'.")

            if ("part_deta" in variables) or ("part_dphi" in variables):
                if "reco_jet_p4s" not in cols:
                    raise KeyError(f"Se pidió dη/dφ pero el archivo {ruta} no tiene 'reco_jet_p4s'.")
                jet_p4 = _safe_as_array(table["reco_jet_p4s"])    # [njet, 4] o struct

            # Desempaqueta 4-vectores de partículas
            px, py, pz, E = _unpack_p4(cand_p4)

            # Desempaqueta 4-vector del jet si hace falta
            if jet_p4 is not None:
                jpx, jpy, jpz, jE = _unpack_p4(jet_p4)
                # asegúrate de tener eje por jet: si viene [njet,1] -> aplana
                if ak.num(jpx, axis=-1) == 1:
                    jpx, jpy, jpz, jE = jpx[..., 0], jpy[..., 0], jpz[..., 0], jE[..., 0]

                jeta = _eta_from_p(jpx, jpy, jpz)
                jphi = _phi_from_p(jpx, jpy)

            # Calcula derivados por partícula
            out = {}

            # 4-vector plano estilo JetClass
            if "part_px" in variables:      out["part_px"] = px
            if "part_py" in variables:      out["part_py"] = py
            if "part_pz" in variables:      out["part_pz"] = pz
            if "part_energy" in variables:  out["part_energy"] = E

            # dη, dφ relativos al eje del jet
            if ("part_deta" in variables) or ("part_dphi" in variables):
                peta = _eta_from_p(px, py, pz)
                pphi = _phi_from_p(px, py)
                # Broadcast eje del jet (njet,) -> (njet, npart)
                if "part_deta" in variables:
                    out["part_deta"] = peta - jeta[:, None]
                if "part_dphi" in variables:
                    # usar helper Δφ con broadcasting numpy
                    dphi = _delta_phi(ak.to_numpy(pphi), ak.to_numpy(jphi)[:, None])
                    out["part_dphi"] = ak.Array(dphi)

            # Construye Awkward record con solo lo pedido
            ak_array = ak.zip(out, depth_limit=1)

            # df_name y origin
            dataset_name = os.path.basename(nombre_archivo).split('.')[0]
            ak_array = ak.with_field(ak_array, dataset_name, "df_name")
            origin = dataset_name.split('_')[0]
            ak_array = ak.with_field(ak_array, origin, "origin")

            arrays_list.append(ak_array)

    if not arrays_list:
        raise RuntimeError("No se construyó ningún array. ¿Rutas/columnas correctas?")

    return ak.concatenate(arrays_list, axis=0)