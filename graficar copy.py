from formulas import *
from cortes import *
import matplotlib.pyplot as plt
import seaborn as sns

################################################################################
################################# GRAFICAR #####################################
################################################################################



def graficar(df_all, variable, derecha = True, graficar_significancia = True, graficar_eficiencia = True, aplicar_weights = True):

    # configuraciones para el gráfico
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams['font.size'] = 24 # estaba en 14
    plt.rcParams['text.usetex'] = True
    plt.rcParams['font.family'] = "serif"
    plt.style.use('classic')


    ################# ELIJO LA FORMA DEL GRAFICO DEPENDIENDO LO QUE QUEREMOS GRAFICAR ################


    if ((graficar_eficiencia == True) and (graficar_significancia == True)):
        fig, axes = plt.subplots(3,1, figsize=(10,12), sharex=True, sharey=False,  gridspec_kw={'height_ratios': [2.5, 1.2, 1.2]})
        #fig.tight_layout(pad=0.4, w_pad=0.5, h_pad=1.0)
        #fig.tight_layout(fig)
        
        ###################################### TO DO : ################################
        ###################### CORREGIR LOS BORDES DEL GRAFICO #######################
        
        eje_histograma = axes[0]
        eje_significancia = axes[1]
        eje_eficiencia = axes[2]

    elif ((graficar_eficiencia == False) and (graficar_significancia == False)):
        fig, axes = plt.subplots(1,1, figsize=(10,12), sharex=True, sharey=False)
        eje_histograma = axes

    elif ((graficar_eficiencia == True) and (graficar_significancia == False)):
        fig, axes = plt.subplots(2,1, figsize=(10,12), sharex=True, sharey=False)
        eje_histograma = axes[0]
        eje_eficiencia = axes[1]
    
    else: # ((graficar_eficiencia == False) and (graficar_significancia == True))
        fig, axes = plt.subplots(2,1, figsize=(10,12), sharex=True, sharey=False)
        eje_histograma = axes[0]
        eje_significancia = axes[1]


    ################## MODIFICACION DATOS PARA GRAFICAR ##########################


    # pocentajes 
    porcentaje_bajo = 0.02
    porcentaje_alto = 0.98

    # elimino los valores extremos de df_all
    low_data = df_all.loc["signal"][variable].quantile(porcentaje_bajo)
    high_data  = df_all.loc["signal"][variable].quantile(porcentaje_alto) 
    df_all = df_all[(df_all[variable]>low_data) & (df_all[variable]<high_data)]

    best_cut_eficiencia = find_best_cut(df_all, variable, "eficiencia", derecha)
    best_cut_significancia = find_best_cut(df_all, variable, "significancia", derecha)


    ################## GRAFICO DE SIGNIFICANCIA ##########################


    if graficar_significancia == True:
        # calculo la significancia de la variable introducida
        cortes, significancia_variable = barrido_significancia_variable(df_all, variable, derecha)
        #Scatter de la significancia.
        scatter_significancia = sns.scatterplot(ax = eje_significancia, x = cortes, y = significancia_variable, marker=(8,2,0), color='coral', s=75) #Grafico pequeño
        scatter_significancia.set_xlabel(variable, fontdict={'size':12})
        scatter_significancia.set_ylabel('Significance', fontdict={'size':12})
        scatter_significancia.axvline(x = best_cut_significancia, color = 'red', label = 'corte significancia')
 

    # datos previos de los histogramas
    # color_palette = sns.color_palette("hls", len(backgrounds))
    # my_binwidth = (df_all.loc["signal"][variable].max() - df_all.loc["signal"][variable].min())/100.
    n_bins = 50

    ################## HISTOGRAMA DE LOS DATOS ##########################
    # if aplicar_weights == True:
    #     weight_signal = calc_weight(signal)
    # else:
    #     weight_signal = np.ones(signal.shape[0])


    histoplot = sns.histplot(ax=eje_histograma, 
                             data=df_all, 
                             x=variable, 
                             hue=df_all.index.get_level_values('df_name'),
                             legend=True,
                             alpha=0.05,  
                             stat='density', 
                             common_norm=False, 
                             binrange=(df_all.loc["signal"][variable].min(), df_all.loc["signal"][variable].max()), 
                             binwidth = (df_all.loc["signal"][variable].max() - df_all.loc["signal"][variable].min())/n_bins,  
                             weights=calc_weight(df_all), 
                             element="step", 
                            #  fill=False,
                             )
    

    #se ponen labels y legends en el grafico
    histoplot.set_xlabel(str(variable), fontdict={'size':12})
    histoplot.set_ylabel('Normalised Events for ' + str(variable) , fontdict={'size':12})
    histoplot.ticklabel_format(style='plain', axis='y')
    histoplot.axvline(x = best_cut_significancia, color = 'red', label = 'corte significancia')
    histoplot.axvline(x = best_cut_eficiencia, color = 'blue', label = 'corte significancia')


    ################## GRAFICO DE EFICIENCIA ##########################
    # color_palette = sns.color_palette("hls", len(backgrounds))
    if graficar_eficiencia == True:

        ######################### EFICIENCIA ##########################
        
        eficiencias_signal = calc_eficiencias(df_all, variable, derecha).query('origin=="signal"')
        scatter_eficiencia = sns.scatterplot(ax = eje_eficiencia, 
                                             data=eficiencias_signal, 
                                             x = "cortes", 
                                             y = "eficiencias", 
                                             color = 'black', 
                                            #  hue=df_eficiencias.index.get_level_values('df_name'),
                                             #legend=True,
                                             marker=(8,2,0), 
                                             s=75)


        # modificaciones graficos eficiencias
        scatter_eficiencia.set_xlabel(variable, fontdict={'size':12})
        scatter_eficiencia.set_ylabel('Efficiency', fontdict={'size':12})
        
        ######################### REJECTION ##########################

        # calculo y grafico el background rejection de signal
        bk_rejection_background = calc_bk_rejection(df_all, variable, derecha).query('origin == "background"')
        sns.scatterplot(data=bk_rejection_background, 
                        x="cortes", 
                        y="bk_rejection", 
                        # color = 'black', 
                        hue=bk_rejection_background.index.get_level_values('df_name'),
                        #label = "bk rejection signal",
                        #legend=True, 
                        marker=(8,2,0), 
                        s=30
                        )

        # calculo el background rejection de todos los backgrounds unidos
        bk_rejection_all_background = calc_bk_rejection_all_background(df_all, variable, derecha)
        sns.scatterplot(data=bk_rejection_all_background, 
                        x="cortes", 
                        y="bk_rejection", 
                        color = 'black', 
                        # hue=bk_rejection_background.index.get_level_values('df_name'),
                        #label = "bk rejection signal",
                        #legend=True, 
                        marker=(8,2,0), 
                        s=30
                        )
        
        # grafico de la linea de corte
        scatter_eficiencia.axvline(x = best_cut_eficiencia, color = 'blue', label = 'corte eficiencia')
        
        ####################### BARRAS DE ERROR ##########################
        #Calculo la desviación estándar de la lista eficiencia y se agregan al gráfico de eficiencia.
        # std = np.std(eficiencia_variable)
        plt.errorbar(x = eficiencias_signal["cortes"], 
                     y = eficiencias_signal["eficiencias"], 
                     yerr = np.sqrt(1/eficiencias_signal["n_datos"]), # multiplicar por desviacion estandar?, tendría que guardarla en la funcion de las eficiencias
                     fmt='none', 
                     linestyle='none')
        #plt.xlim(0,1000)
    
    
    
    #plt.savefig('complete_Graph1_MET.eps', format = 'eps')
    #plt.savefig('complete_Graph1_MET.pdf', format = 'pdf')
    #plt.legend()
    plt.show()

    ############## VIOLIN PLOT ####################
    # sns.violinplot(data=df_all, x=variable, y=df_all.index.get_level_values('df_name'))
    # plt.show()

    ############## PIE PLOT ####################
    # df_all.groupby(level='origin').size().plot(kind='pie', autopct='%1.1f%%', startangle=90)
    # plt.show()

import awkward as ak
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # necesario para 3D

# -------------------------------------------------------------------
# 0) CONFIGURACIÓN DE MAPEO
# -------------------------------------------------------------------
import awkward as ak
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, ListedColormap
from matplotlib.cm import ScalarMappable

# Mapa de shapes según tipo de partícula
_shape_map = {
    "photon":         "*",
    "electron":       "^",
    "muon":           "v",
    "charged_hadron": "o",
    "neutral_hadron": "s",
}

def _particle_type_labels(ak_array, jet_idx):
    arr = ak_array
    mask_ph = ak.to_numpy(arr["part_isPhoton"][jet_idx])
    mask_el = ak.to_numpy(arr["part_isElectron"][jet_idx])
    mask_mu = ak.to_numpy(arr["part_isMuon"][jet_idx])
    mask_ch = ak.to_numpy(arr["part_isChargedHadron"][jet_idx])
    mask_nh = ak.to_numpy(arr["part_isNeutralHadron"][jet_idx])
    n = len(mask_ph)
    tipos = np.full(n, "other", dtype=object)
    tipos[mask_ph] = "photon"
    tipos[mask_el] = "electron"
    tipos[mask_mu] = "muon"
    tipos[mask_ch] = "charged_hadron"
    tipos[mask_nh] = "neutral_hadron"
    return tipos

# -------------------------------------------------------------------
# 1) HISTOGRAMA DE CONTADORES POR JET
# -------------------------------------------------------------------
# def plot_particle_counts_per_jet(ak_array,
#                                  part_field,
#                                  label_field="origin",
#                                  bins=50,
#                                  alpha=0.6,
#                                  density=False,
#                                  mode="overlay"):
#     """
#     part_field: campo booleano de awkward (e.g. "part_isPhoton").
#     label_field: e.g. "origin".
#     mode: "overlay" (viejo), "grouped" (barras lado a lado),
#           "subplots" (un subplot por etiqueta).
#     """
#     # recabar datos
#     labels = np.unique(ak.to_numpy(ak_array[label_field]))
#     # para cada etiqueta, contamos por jet
#     counts = {
#         lab: ak.to_numpy(
#             ak.sum(ak_array[part_field][ak_array[label_field]==lab], axis=1)
#         )
#         for lab in labels
#     }

#     if mode == "overlay":
#         plt.figure()
#         for lab, vals in counts.items():
#             plt.hist(vals, bins=bins, alpha=alpha,
#                      density=density, label=str(lab))
#         plt.legend()

#     elif mode == "grouped":
#         # calculamos bins globales
#         all_vals = np.concatenate(list(counts.values()))
#         _, edges = np.histogram(all_vals, bins=bins)
#         centers   = (edges[:-1] + edges[1:]) / 2
#         nl        = len(labels)
#         width     = (edges[1] - edges[0]) / (nl + 1)

#         plt.figure()
#         for i, lab in enumerate(labels):
#             cts, _ = np.histogram(counts[lab], bins=edges)
#             # desplazamos cada barra
#             offs = centers - (nl*width)/2 + i*width + width/2
#             plt.bar(offs, cts, width=width,
#                     alpha=alpha, label=str(lab))
#         plt.legend()

#     elif mode == "subplots":
#         fig, axs = plt.subplots(1, len(labels),
#                                 figsize=(4*len(labels), 4),
#                                 sharey=True)
#         if len(labels)==1:
#             axs = [axs]
#         for ax, lab in zip(axs, labels):
#             ax.hist(counts[lab], bins=bins,
#                     alpha=alpha, density=density)
#             ax.set_title(str(lab))
#             ax.grid(True)
#         plt.tight_layout()

#     else:
#         raise ValueError("mode debe ser 'overlay', 'grouped' o 'subplots'")

#     plt.xlabel(f"Número de partículas ({part_field}) por jet")
#     plt.ylabel("Frecuencia" + (" (densidad)" if density else ""))
#     plt.title(f"Conteo de {part_field}")
#     plt.grid(True)
#     plt.show()

############################################################################################

# import numpy as np
# import awkward as ak
# import matplotlib.pyplot as plt

# def plot_particle_counts_per_jet(ak_array,
#                                  part_field,
#                                  label_field="origin",
#                                  bins=50,
#                                  alpha=0.6,
#                                  density=False,
#                                  mode="overlay"):
#     """
#     part_field: campo booleano de awkward (e.g. "part_isPhoton").
#     label_field: e.g. "origin".
#     mode: "overlay" (viejo), "grouped" (barras lado a lado),
#           "subplots" (un subplot por etiqueta).
#     """
#     # recabar datos
#     labels = np.unique(ak.to_numpy(ak_array[label_field]))
#     # para cada etiqueta, contamos por jet
#     counts = {
#         lab: ak.to_numpy(
#             ak.sum(ak_array[part_field][ak_array[label_field]==lab], axis=1)
#         )
#         for lab in labels
#     }

#     # —— CAMBIO MÍNIMO: calcular edges globales una sola vez, sin concatenar —— #
#     # min y max por grupo (evita crear un vector gigante)
#     mins = [np.min(v) for v in counts.values() if v.size > 0]
#     maxs = [np.max(v) for v in counts.values() if v.size > 0]
#     if len(mins) == 0:
#         print("No hay datos para graficar.")
#         return

#     vmin = float(np.min(mins))
#     vmax = float(np.max(maxs))
#     if vmin == vmax:
#         # evita bins degenerados si todo es el mismo valor
#         vmin -= 0.5
#         vmax += 0.5
#     # bordes comunes (simples y rápidos)
#     edges = np.linspace(vmin, vmax, int(bins) + 1)
#     # ———————————————————————————————————————————————————————————————— #

#     if mode == "overlay":
#         plt.figure()
#         for lab, vals in counts.items():
#             plt.hist(vals, bins=edges, alpha=alpha,  # <- usar edges
#                      density=density, label=str(lab))
#         plt.legend()

#     elif mode == "grouped":
#         # usamos los edges ya calculados (sin concatenar todo)
#         centers   = (edges[:-1] + edges[1:]) / 2
#         nl        = len(labels)
#         width     = (edges[1] - edges[0]) / (nl + 1)

#         plt.figure()
#         for i, lab in enumerate(labels):
#             cts, _ = np.histogram(counts[lab], bins=edges)
#             # desplazamos cada barra
#             offs = centers - (nl*width)/2 + i*width + width/2
#             plt.bar(offs, cts, width=width,
#                     alpha=alpha, label=str(lab))
#         plt.legend()

#     elif mode == "subplots":
#         fig, axs = plt.subplots(1, len(labels),
#                                 figsize=(4*len(labels), 4),
#                                 sharey=True)
#         if len(labels)==1:
#             axs = [axs]
#         for ax, lab in zip(axs, labels):
#             ax.hist(counts[lab], bins=edges,      # <- usar edges
#                     alpha=alpha, density=density)
#             ax.set_title(str(lab))
#             ax.grid(True)
#         plt.tight_layout()

#     else:
#         raise ValueError("mode debe ser 'overlay', 'grouped' o 'subplots'")

#     plt.xlabel(f"Número de partículas ({part_field}) por jet")
#     plt.ylabel("Frecuencia" + (" (densidad)" if density else ""))
#     plt.title(f"Conteo de {part_field}")
#     plt.grid(True)
#     plt.show()

############################################################################

# import numpy as np
# import awkward as ak
# import matplotlib.pyplot as plt

# def plot_particle_counts_per_jet(ak_array,
#                                  part_field,
#                                  label_field="origin",
#                                  bins=50,
#                                  alpha=0.6,
#                                  density=False,
#                                  mode="overlay",
#                                  plot_range=None):   # <-- NUEVO
#     """
#     part_field: campo booleano de awkward (e.g. "part_isPhoton").
#     label_field: e.g. "origin".
#     mode: "overlay" (viejo), "grouped" (barras lado a lado),
#           "subplots" (un subplot por etiqueta).
#     plot_range: tupla (xmin, xmax) para fijar rango y bins comunes.
#     """
#     # recabar datos
#     labels = np.unique(ak.to_numpy(ak_array[label_field]))
#     counts = {
#         lab: ak.to_numpy(
#             ak.sum(ak_array[part_field][ak_array[label_field]==lab], axis=1)
#         )
#         for lab in labels
#     }

#     # —— edges globales —— #
#     if plot_range is not None:
#         vmin, vmax = plot_range              # <-- usa el rango pedido
#         edges = np.linspace(vmin, vmax, int(bins) + 1)
#     else:
#         mins = [np.min(v) for v in counts.values() if v.size > 0]
#         maxs = [np.max(v) for v in counts.values() if v.size > 0]
#         if len(mins) == 0:
#             print("No hay datos para graficar.")
#             return
#         vmin = float(np.min(mins)); vmax = float(np.max(maxs))
#         if vmin == vmax:
#             vmin -= 0.5; vmax += 0.5
#         edges = np.linspace(vmin, vmax, int(bins) + 1)
#     # ———————————————— #

#     if mode == "overlay":
#         plt.figure()
#         for lab, vals in counts.items():
#             plt.hist(vals, bins=edges, alpha=alpha, density=density, label=str(lab))
#         plt.legend()

#     elif mode == "grouped":
#         centers = (edges[:-1] + edges[1:]) / 2
#         nl = len(labels)
#         width = (edges[1] - edges[0]) / (nl + 1)

#         plt.figure()
#         for i, lab in enumerate(labels):
#             cts, _ = np.histogram(counts[lab], bins=edges)
#             offs = centers - (nl*width)/2 + i*width + width/2
#             plt.bar(offs, cts, width=width, alpha=alpha, label=str(lab))
#         plt.legend()

#     elif mode == "subplots":
#         fig, axs = plt.subplots(1, len(labels), figsize=(4*len(labels), 4), sharey=True)
#         if len(labels)==1:
#             axs = [axs]
#         for ax, lab in zip(axs, labels):
#             ax.hist(counts[lab], bins=edges, alpha=alpha, density=density)
#             ax.set_title(str(lab))
#             ax.grid(True)
#         plt.tight_layout()

#     else:
#         raise ValueError("mode debe ser 'overlay', 'grouped' o 'subplots'")

#     plt.xlabel(f"Número de partículas ({part_field}) por jet")
#     plt.ylabel("Frecuencia" + (" (densidad)" if density else ""))
#     plt.title(f"Conteo de {part_field}")
#     plt.grid(True)
#     if plot_range is not None:               # <-- fija el rango del eje x
#         plt.xlim(plot_range)
#     plt.show()

import numpy as np
import awkward as ak
import matplotlib.pyplot as plt

def plot_particle_counts_per_jet(ak_array,
                                 part_field,
                                 label_field="origin",
                                 bins=50,
                                 alpha=0.6,
                                 density=False,
                                 mode="overlay",
                                 plot_range=None,
                                 label_names=None):  # <-- NUEVO
    """
    label_names:
      - list del mismo largo que 'labels' (en el orden en que aparecen)
      - o dict {valor_label: "nombre legible"}
    """
    # recabar datos
    # (opcional: preservar orden de aparición, no el orden alfabético)
    labs_np = ak.to_numpy(ak_array[label_field])
    unique_vals, first_idx = np.unique(labs_np, return_index=True)
    labels = unique_vals[np.argsort(first_idx)]  # <-- orden estable

    # resolver mapeo de nombres legibles
    if label_names is None:
        name_of = {lab: str(lab) for lab in labels}
    elif isinstance(label_names, dict):
        name_of = {lab: label_names.get(lab, str(lab)) for lab in labels}
    else:
        # asumimos lista
        if len(label_names) != len(labels):
            raise ValueError("label_names (lista) debe tener el mismo largo que 'labels'.")
        name_of = {lab: label_names[i] for i, lab in enumerate(labels)}

    # para cada etiqueta, contamos por jet
    counts = {
        lab: ak.to_numpy(
            ak.sum(ak_array[part_field][ak_array[label_field]==lab], axis=1)
        )
        for lab in labels
    }

    # —— edges globales —— #
    if plot_range is not None:
        vmin, vmax = plot_range
        edges = np.linspace(vmin, vmax, int(bins) + 1)
    else:
        mins = [np.min(v) for v in counts.values() if v.size > 0]
        maxs = [np.max(v) for v in counts.values() if v.size > 0]
        if len(mins) == 0:
            print("No hay datos para graficar.")
            return
        vmin = float(np.min(mins)); vmax = float(np.max(maxs))
        if vmin == vmax:
            vmin -= 0.5; vmax += 0.5
        edges = np.linspace(vmin, vmax, int(bins) + 1)

    if mode == "overlay":
        plt.figure()
        for lab, vals in counts.items():
            plt.hist(vals, bins=edges, alpha=alpha, density=density,
                     label=name_of[lab])  # <-- usa nombre legible
        plt.legend()

    elif mode == "grouped":
        centers = (edges[:-1] + edges[1:]) / 2
        nl = len(labels)
        width = (edges[1] - edges[0]) / (nl + 1)
        plt.figure()
        for i, lab in enumerate(labels):
            cts, _ = np.histogram(counts[lab], bins=edges)
            offs = centers - (nl*width)/2 + i*width + width/2
            plt.bar(offs, cts, width=width, alpha=alpha, label=name_of[lab])  # <-- aquí
        plt.legend()

    elif mode == "subplots":
        fig, axs = plt.subplots(1, len(labels),
                                figsize=(4*len(labels), 4),
                                sharey=True)
        if len(labels)==1:
            axs = [axs]
        for ax, lab in zip(axs, labels):
            ax.hist(counts[lab], bins=edges, alpha=alpha, density=density)
            ax.set_title(name_of[lab])  # <-- título legible
            ax.grid(True)
        plt.tight_layout()

    else:
        raise ValueError("mode debe ser 'overlay', 'grouped' o 'subplots'")

    plt.xlabel(f"Número de partículas ({part_field}) por jet")
    plt.ylabel("Frecuencia" + (" (densidad)" if density else ""))
    plt.title(f"Conteo de {part_field}")
    plt.grid(True)
    if plot_range is not None:
        plt.xlim(plot_range)
    plt.show()




# -------------------------------------------------------------------
# 2) HISTOGRAMA DE VARIABLE ESCALAR DE JET (legacy overlay)
# -------------------------------------------------------------------
def plot_jet_scalar(ak_array,
                    field,
                    label_field="origin",
                    bins=50,
                    alpha=0.6,
                    density=False):
    labels = np.unique(ak.to_numpy(ak_array[label_field]))
    plt.figure()
    for lab in labels:
        data = ak.to_numpy(ak_array[field][ak_array[label_field]==lab])
        plt.hist(data, bins=bins, alpha=alpha,
                 density=density, label=str(lab))
    plt.legend()
    plt.xlabel(field)
    plt.ylabel("Frecuencia" + (" (densidad)" if density else ""))
    plt.title(f"Distribución de {field} por {label_field}")
    plt.grid(True)
    plt.show()


# -------------------------------------------------------------------
# 3) SCATTER 2D + QUIVER con formas y colores
# -------------------------------------------------------------------
def plot_jet_particles_2d(ak_array,
                          jet_index,
                          size=50,
                          alpha=0.8,
                          scale_quiver=0.3,
                          cmap_charge="RdBu_r",
                          cmap_quiver="viridis"):
    """
    2D scatter (Δη, Δφ) con fondo negro:
      - shapes según tipo (photon, electron, muon, charged_hadron, neutral_hadron)
      - color de los markers = carga continua (charge) mapeada en cmap_charge
      - flechas unitarias de dirección (px,py)/|pT| * scale_quiver,
        coloreadas según pz en cmap_quiver
    """

    arr = ak_array

    # 1) Extraer flags como numpy
    ip   = ak.to_numpy(arr["part_isPhoton"][jet_index])
    ie   = ak.to_numpy(arr["part_isElectron"][jet_index])
    im   = ak.to_numpy(arr["part_isMuon"][jet_index])
    ich  = ak.to_numpy(arr["part_isChargedHadron"][jet_index])
    inh  = ak.to_numpy(arr["part_isNeutralHadron"][jet_index])

    # 2) Extras: deta, dphi, px, py, pz, charge
    deta   = ak.to_numpy(arr["part_deta"][jet_index])
    dphi   = ak.to_numpy(arr["part_dphi"][jet_index])
    px     = ak.to_numpy(arr["part_px"][jet_index])
    py     = ak.to_numpy(arr["part_py"][jet_index])
    pz     = ak.to_numpy(arr["part_pz"][jet_index])
    charge = ak.to_numpy(arr["part_charge"][jet_index])

    # 3) Clasificación Python
    tipos = []
    for i in range(len(ip)):
        if ip[i]:
            tipos.append("photon")
        elif ie[i]:
            tipos.append("electron")
        elif im[i]:
            tipos.append("muon")
        elif ich[i]:
            tipos.append("charged_hadron")
        elif inh[i]:
            tipos.append("neutral_hadron")
        else:
            tipos.append(None)
    tipos = np.array(tipos, dtype=object)

    # 4) Filtrar out los None
    mask = tipos != None
    deta, dphi, px, py, pz, charge, tipos = (
        deta[mask], dphi[mask],
        px[mask], py[mask],
        pz[mask], charge[mask],
        tipos[mask]
    )

    # 5) Preparar figura fondo negro
    fig, ax = plt.subplots(figsize=(7,7))
    fig.patch.set_facecolor("black")
    ax.set_facecolor("green")

    # 6) Scatter por tipo y color por carga
    norm_charge = Normalize(vmin=charge.min(), vmax=charge.max())
    for tipo in ["photon","electron","muon","charged_hadron","neutral_hadron"]:
        sel = tipos == tipo
        ax.scatter(deta[sel], dphi[sel],
                   marker=_shape_map[tipo],
                   c=charge[sel],
                   cmap=cmap_charge,
                   norm=norm_charge,
                   s=size,
                   alpha=alpha,
                   label=tipo)

    # 7) Flechas unitarias (dirección pT) coloreadas por pz
    pT = np.hypot(px, py)
    dx = (px / pT) * scale_quiver
    dy = (py / pT) * scale_quiver

    norm_pz = Normalize(vmin=pz.min(), vmax=pz.max())
    Q = ax.quiver(deta, dphi, dx, dy, pz,
                  cmap=cmap_quiver,
                  norm=norm_pz,
                  angles="xy",
                  scale_units="xy",
                  scale=1,
                  width=0.003,
                  alpha=alpha*0.9)

    # 8) Dos barras de color
    cbar_pz = fig.colorbar(Q, ax=ax,
                          label="p_z",
                          fraction=0.046,
                          pad=0.02)
    sm_charge = ScalarMappable(norm=norm_charge,
                               cmap=plt.get_cmap(cmap_charge))
    sm_charge.set_array([])
    cbar_ch = fig.colorbar(sm_charge, ax=ax,
                           label="charge",
                           fraction=0.046,
                           pad=0.10)

    # 9) Ajustes de estilo (texto blanco, grid suave)
    ax.set_title(f"Jet #{jet_index}: shapes=tipo, color=carga, flechas=dir(pT)→pz",
                 color="white")
    ax.set_xlabel("Δη", color="white")
    ax.set_ylabel("Δφ", color="white")
    ax.legend(title="Tipo",
              loc="upper right",
              bbox_to_anchor=(1.3,1),
              facecolor="black",
              edgecolor="white",
              labelcolor="white")
    ax.tick_params(colors="white")
    ax.grid(color="gray", linestyle="--", alpha=0.3)

    for cbar in (cbar_pz, cbar_ch):
        cbar.ax.yaxis.set_tick_params(color="white")
        cbar.outline.set_edgecolor("white")
        cbar.ax.yaxis.label.set_color("white")

    plt.tight_layout()
    plt.show()


# -------------------------------------------------------------------
# 4) SCATTER 3D de p = (px,py,pz), coloreado por pz
# -------------------------------------------------------------------
def plot_jet_particles_3d(ak_array,
                          jet_index,
                          size=30,
                          alpha=0.8,
                          cmap="bwr"):
    """
    Scatter 3D de (px,py,pz) para el jet `jet_index`, coloreado por pz,
    y marker según tipo.
    """
    px     = ak.to_numpy(ak_array["part_px"][jet_index])
    py     = ak.to_numpy(ak_array["part_py"][jet_index])
    pz     = ak.to_numpy(ak_array["part_pz"][jet_index])
    tipos  = _particle_type_labels(ak_array, jet_index)
    cvals  = pz  # color según pz
    norm   = plt.Normalize(vmin=min(pz), vmax=max(pz))

    fig = plt.figure(figsize=(7,7))
    ax  = fig.add_subplot(111, projection="3d")

    for tipo in np.unique(tipos):
        sel = tipos == tipo
        sc = ax.scatter(px[sel], py[sel], pz[sel],
                        marker=_shape_map.get(tipo,"x"),
                        c=cvals[sel],
                        cmap=cmap,
                        norm=norm,
                        s=size,
                        alpha=alpha,
                        label=tipo)

    ax.set_xlabel("px")
    ax.set_ylabel("py")
    ax.set_zlabel("pz")
    ax.set_title(f"Jet #{jet_index}  (pz→color, type→shape)")
    ax.legend()
    cbar = fig.colorbar(sc, ax=ax, shrink=0.6)
    cbar.set_label("pz")
    plt.show()


# -------------------------------------------------------------------
# 5) UTILIDAD: iterar varios jets
# -------------------------------------------------------------------
def plot_multiple_jets(ak_array, jet_indices, **kwargs):
    for idx in jet_indices:
        plot_jet_particles_2d(ak_array, idx, **kwargs)


# Utilidades
import awkward as ak
import numpy as np

def describe(ak_array, column):
    """
    Simula pandas .describe() sobre una columna escalar:
      count, mean, std, min, 25%, 50%, 75%, max.
    """
    arr = ak_array[column]
    # convertir a numpy plano
    vals = ak.to_numpy(arr)
    return {
        "count": vals.size,
        "mean":  float(np.mean(vals)),
        "std":   float(np.std(vals, ddof=1)),
        "min":   float(np.min(vals)),
        "25%":   float(np.percentile(vals, 25)),
        "50%":   float(np.percentile(vals, 50)),
        "75%":   float(np.percentile(vals, 75)),
        "max":   float(np.max(vals)),
    }

def loc(ak_array, index, column=None):
    """
    Simula pandas .loc:
      - loc(ak_array, idx) → dict con {col: valor_o_lista}
      - loc(ak_array, idx, col) → solo el valor o lista de esa columna
    """
    # Atajo para una sola columna
    if column is not None:
        # ak_array[column][index] puede ser escalar o array
        return ak.to_list(ak_array[column][index])
    # Si no, recorremos todas las columnas
    datos = {}
    for field in ak_array.fields:
        datos[field] = ak.to_list(ak_array[field][index])
    return datos

def describe_by_origin(ak_array, column, label_field="origin"):
    """
    Agrupa ak_array por label_field (p.ej. 'origin') y para cada grupo
    calcula count, mean, std, min, 25%, 50%, 75%, max de `column`.
    
    Devuelve un dict:
      {
        label1: {"count":…, "mean":…, …},
        label2: {"count":…, "mean":…, …},
        …
      }
    """
    # extraer todas las etiquetas únicas de origin
    labels = np.unique(ak.to_numpy(ak_array[label_field]))
    resumen = {}
    for lab in labels:
        # máscara de jets con origin == lab
        mask = ak_array[label_field] == lab
        # valores numpy de la columna, solo para ese grupo
        vals = ak.to_numpy(ak_array[column][mask])
        resumen[lab] = {
            "count": vals.size,
            "mean":  float(np.mean(vals)),
            "std":   float(np.std(vals, ddof=1)),
            "min":   float(np.min(vals)),
            "25%":   float(np.percentile(vals, 25)),
            "50%":   float(np.percentile(vals, 50)),
            "75%":   float(np.percentile(vals, 75)),
            "max":   float(np.max(vals)),
        }
    return resumen






import awkward as ak
import numpy as np
import matplotlib.pyplot as plt

import awkward as ak
import numpy as np
import matplotlib.pyplot as plt

def hist(ak_array,
         column,
         label_field="origin",
         bins=50,
         alpha=0.6,
         density=False,
         value_range=None,
         mode="overlay",
         figsize=(7,5)):
    """
    Histograma de una columna de arrays (e.g. 'part_px'), agrupado por label_field.

    Parámetros:
      ak_array   : Awkward Array con tus jets
      column     : nombre de la columna a graficar (string)
      label_field: columna de agrupación (por defecto "origin")
      bins       : número de bins (int) o secuencia de edges
      alpha      : transparencia de las barras
      density    : si True normaliza área a 1
      value_range: tupla (min, max) para filtrar valores antes de graficar
      mode       : "overlay" | "grouped" | "subplots"
      figsize    : tamaño del gráfico
    """
    labels = np.unique(ak.to_numpy(ak_array[label_field]))
    # Preparo bin_edges compartidos
    if isinstance(bins, int):
        # calculo edges globales
        # aplasto todo
        all_vals = ak.flatten(ak_array[column])
        all_np   = ak.to_numpy(all_vals)
        if value_range is not None:
            mini, maxi = value_range
            all_np = all_np[(all_np>=mini)&(all_np<=maxi)]
        edges = np.linspace(mini, maxi, bins+1) if value_range is not None \
                else np.histogram_bin_edges(all_np, bins=bins)
    else:
        edges = bins

    # Función auxiliar: obtener valores filtrados de un grupo
    def vals_for(label):
        mask = ak_array[label_field] == label
        flat = ak.flatten(ak_array[column][mask])
        arr  = ak.to_numpy(flat)
        if value_range is not None:
            mini, maxi = value_range
            arr = arr[(arr>=mini)&(arr<=maxi)]
        return arr

    # PLOTEO
    if mode == "overlay":
        plt.figure(figsize=figsize)
        for lab in labels:
            vals = vals_for(lab)
            plt.hist(vals, bins=edges, alpha=alpha,
                     density=density, label=str(lab))
        plt.legend()

    elif mode == "grouped":
        centers = (edges[:-1] + edges[1:]) / 2
        width   = (edges[1] - edges[0]) / (len(labels) + 1)
        plt.figure(figsize=figsize)
        for i, lab in enumerate(labels):
            vals = vals_for(lab)
            cts, _ = np.histogram(vals, bins=edges)
            offs = centers - (len(labels)*width)/2 + i*width + width/2
            plt.bar(offs, cts, width=width,
                    alpha=alpha, label=str(lab))
        plt.legend()

    elif mode == "subplots":
        fig, axs = plt.subplots(1, len(labels),
                                figsize=(4*len(labels),4),
                                sharey=True)
        if len(labels)==1:
            axs = [axs]
        for ax, lab in zip(axs, labels):
            vals = vals_for(lab)
            ax.hist(vals, bins=edges,
                    alpha=alpha, density=density)
            ax.set_title(str(lab))
            ax.grid(True)
        plt.tight_layout()

    else:
        raise ValueError("mode debe ser 'overlay', 'grouped' o 'subplots'")

    plt.xlabel(column)
    plt.ylabel("Densidad" if density else "Conteo")
    if value_range is not None:
        plt.xlim(value_range)
    plt.title(f"Distribución de {column}")
    plt.grid(True)
    plt.show()