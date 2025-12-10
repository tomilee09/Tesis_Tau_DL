# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.metrics import accuracy_score
# from sklearn.metrics import confusion_matrix
# from matplotlib.pylab import rcParams
# from xgboost import plot_tree
# import numpy as np
# import pandas as pd
# import awkward as ak

# # probando la curva de roc
# from sklearn.metrics import RocCurveDisplay
# from sklearn.metrics import roc_curve
# from sklearn.metrics import auc

# from sklearn.decomposition import PCA
# from sklearn.preprocessing import StandardScaler
# from matplotlib.colors import LinearSegmentedColormap
# # from matplotlib.cm import register_cmap
# import matplotlib

# # Estilos opcionales, pero no se usan en los plots pairwise para evitar CMS/ATLAS
# try:
#     import atlas_mpl_style as ampl  # Importa el estilo de atlas si está instalado
#     _HAVE_ATLAS = True
# except Exception:
#     ampl = None
#     _HAVE_ATLAS = False

# try:
#     import mplhep as hep
#     _HAVE_MPLHEP = True
# except Exception:
#     hep = None
#     _HAVE_MPLHEP = False


# # =========================================================
# # Plots pairwise (sin CMS/ATLAS) y etiquetas LaTeX limpias
# # =========================================================
# _PAIRWISE_RC = {
#     "figure.dpi": 140,
#     "savefig.dpi": 200,
#     "font.size": 13,
#     "axes.grid": True,
#     "grid.alpha": 0.25,
#     "axes.spines.top": False,
#     "axes.spines.right": False,
#     "legend.frameon": False,
# }

# LATEX_LABELS = {
#     "HToBB": r"$H\to b\bar{b}$",
#     "HToCC": r"$H\to c\bar{c}$",
#     "HToGG": r"$H\to \gamma\gamma$",
#     "HToWW2Q1L": r"$H\to WW\to 2q\,1\ell\,\nu$",
#     "HToWW4Q": r"$H\to WW\to 4q$",
#     "TTBar": r"$t\bar{t}$ (had.)",
#     "TTBarLep": r"$t\bar{t}$ (lep.)",
#     "WToQQ": r"$W\to q\bar{q}$",
#     "ZToQQ": r"$Z\to q\bar{q}$",
#     "ZJetsToNuNu": r"$Z\to \nu\bar{\nu}$ + jets",
# }


# def label_bonito(nombre):
#     """Devuelve el nombre de proceso en LaTeX si está en el diccionario."""
#     return LATEX_LABELS.get(str(nombre), str(nombre))


# def _delta_phi(phi1, phi2):
#     d = phi1 - phi2
#     return (d + np.pi) % (2 * np.pi) - np.pi


# def _to_numpy_padded(arr, max_particles):
#     """
#     Pad/clip y rellena None con 0; robusto a arrays 1D o ya densos.
#     """
#     a = ak.Array(arr)
#     try:
#         a = ak.pad_none(a, max_particles, axis=0, clip=True)
#     except Exception:
#         a = ak.pad_none(a, max_particles, axis=1, clip=True)
#     a = ak.fill_none(a, 0)
#     return ak.to_numpy(a)


# def pairwise_vars_from_jet(jet, max_particles=64, eps=1e-8):
#     """
#     Calcula variables pairwise para un solo jet.
#     Campos requeridos: part_px, part_py, part_pz, part_energy.
#     Retorna dict con arrays 1D para dR, log_kT, z, log_m2.
#     """
#     px = _to_numpy_padded(jet["part_px"], max_particles)
#     py = _to_numpy_padded(jet["part_py"], max_particles)
#     pz = _to_numpy_padded(jet["part_pz"], max_particles)
#     E = _to_numpy_padded(jet["part_energy"], max_particles)

#     pt = np.sqrt(np.maximum(px * px + py * py, eps))
#     phi = np.arctan2(py, px)
#     eta = 0.5 * np.log(np.maximum(E + pz, eps) / np.maximum(E - pz, eps))

#     eta_i = eta[:, None]
#     eta_j = eta[None, :]
#     phi_i = phi[:, None]
#     phi_j = phi[None, :]
#     dphi = _delta_phi(phi_i, phi_j)
#     deta = eta_j - eta_i
#     dR = np.sqrt(np.maximum(deta * deta + dphi * dphi, eps))

#     pt_i = pt[:, None]
#     pt_j = pt[None, :]
#     kT = np.minimum(pt_i, pt_j) * dR
#     z = np.minimum(pt_i, pt_j) / (pt_i + pt_j + eps)

#     E_i = E[:, None]
#     E_j = E[None, :]
#     px_i = px[:, None]
#     px_j = px[None, :]
#     py_i = py[:, None]
#     py_j = py[None, :]
#     pz_i = pz[:, None]
#     pz_j = pz[None, :]
#     E_sum = E_i + E_j
#     px_sum = px_i + px_j
#     py_sum = py_i + py_j
#     pz_sum = pz_i + pz_j
#     m2 = E_sum * E_sum - (px_sum * px_sum + py_sum * py_sum + pz_sum * pz_sum)
#     m2 = np.maximum(m2, eps)

#     N = len(pt)
#     mask_valid = pt > 0
#     mask_mat = mask_valid[:, None] & mask_valid[None, :]
#     offdiag = ~np.eye(N, dtype=bool)
#     keep = mask_mat & offdiag

#     out = {
#         "dR": dR[keep],
#         "log_kT": np.log(np.maximum(kT[keep], eps)),
#         "z": z[keep],
#         "log_m2": np.log(np.maximum(m2[keep], eps)),
#     }
#     return out


# def recolectar_pairwise(
#     ak_array,
#     label_field="origin",
#     label_value=None,
#     n_jets=2000,
#     max_particles=64,
#     seed=42,
# ):
#     """
#     Junta variables pairwise de muchos jets (opcional filtro por clase).
#     """
#     rng = np.random.default_rng(seed)

#     if label_value is not None:
#         ak_sel = ak_array[ak_array[label_field] == label_value]
#     else:
#         ak_sel = ak_array

#     n = len(ak_sel)
#     n_use = min(n_jets, n)
#     idx = rng.choice(n, size=n_use, replace=False) if n_use < n else np.arange(n)
#     ak_sub = ak_sel[idx]

#     acum = {"dR": [], "log_kT": [], "z": [], "log_m2": []}
#     for jet in ak_sub:
#         pv = pairwise_vars_from_jet(jet, max_particles=max_particles)
#         for k in acum:
#             acum[k].append(pv[k])

#     for k in acum:
#         acum[k] = np.concatenate(acum[k], axis=0) if len(acum[k]) else np.array([])
#     return acum


# def plot_pairwise_hists(pairwise_dicts, labels, outpath=None, bins=60):
#     """
#     Histogramas de dR/log_kT/z/log_m2 con estilo limpio (sin CMS/ATLAS).
#     """
#     rc_backup = plt.rcParams.copy()
#     plt.rcParams.update(_PAIRWISE_RC)

#     variables = [
#         ("dR", r"$\Delta R_{ij}$"),
#         ("log_kT", r"$\log(k_T)$"),
#         ("z", r"$z$"),
#         ("log_m2", r"$\log(m_{ij}^2)$"),
#     ]

#     fig, axes = plt.subplots(2, 2, figsize=(11, 8))
#     axes = axes.ravel()

#     for ax, (key, title) in zip(axes, variables):
#         for d, lab in zip(pairwise_dicts, labels):
#             x = d.get(key, np.array([]))
#             if x.size == 0:
#                 continue
#             lo, hi = np.quantile(x, [0.01, 0.99])
#             x_plot = x[(x >= lo) & (x <= hi)]
#             ax.hist(
#                 x_plot,
#                 bins=bins,
#                 density=True,
#                 histtype="step",
#                 linewidth=2,
#                 label=lab,
#             )

#         ax.set_title(title)
#         ax.set_ylabel("densidad")
#         ax.legend(loc="best")

#     fig.tight_layout()
#     if outpath:
#         fig.savefig(outpath)
#     plt.show()
#     plt.rcParams.update(rc_backup)


# # grafico las desiciones que tomo el arbol
# def grafico_decisiones(modelo):
#     rcParams['figure.figsize'] = 200,500
#     plot_tree(modelo)
#     plt.show()



# # ver presición del modelo
# def precision(modelo, X_test, y_test):
#     y_pred = modelo.predict(X_test)
#     y_pred = y_pred>0.5
#     accuracy = accuracy_score(y_test, y_pred)
#     print(f'Precisión del modelo: {accuracy * 100:.2f}%')



# # entrega la matríz del gráfico de confusión, no grafíca
# #                 Predicción Positivo    Predicción Negativo
# # Actual Positivo        TP                    FN
# # Actual Negativo        FP                    TN

# # NOTESE QUE EL FORMATO EN QUE LO ENTREGA SKLEARN POR ALGÚN MOTIVO ES:
# #                 Predicción Positivo    Predicción Negativo
# # Actual Positivo        TN                    FP
# # Actual Negativo        FN                    TP
# def confusion(y_test, y_pred, weight=""):
#     if type(weight) == type(""):
#         m = confusion_matrix(y_test, y_pred)
#     else:
#         m = confusion_matrix(y_test, y_pred, sample_weight=weight)
#     matriz = [[m[1][1], m[1][0]], [m[0][1], m[0][0]]]
#     return matriz
#     # display_matriz = ConfusionMatrixDisplay(confusion_matrix=matriz)
#     # display_matriz.plot()
#     # plt.show()


# # gráfico de confusión de lo predicho respecto a lo que de verdad da
# def plot_matriz(matrix, porcentaje, normalizado):
#     clases = ["VBF", "ggF"]

#     # normalizo los datos dependiendo si son vbf o ggf
#     if normalizado == True:
#         n_datos_vbf = matrix[0][0]+matrix[0][1]
#         n_datos_ggf = matrix[1][0]+matrix[1][1]
#         matriz_confusion = [[matrix[0][0]/n_datos_vbf,matrix[0][1]/n_datos_vbf],
#                             [matrix[1][0]/n_datos_ggf,matrix[1][1]/n_datos_ggf]]
#     else: 
#         matriz_confusion = matrix


#     # Crear una figura y un subplot
#     plt.figure(figsize=(6, 6)) # para que no se vea tan grande
#     plt.matshow(matriz_confusion, cmap="Blues", fignum=1)

#     # Agregar etiquetas
#     for i in range(2):
#         for j in range(2):
#             plt.text(j, i, np.format_float_scientific(matriz_confusion[i][j], precision=3), ha="center", va="center", fontsize=14, color="r")

#     # Configuración de ejes y etiquetas
#     plt.xticks([0, 1], clases)
#     plt.yticks([0, 1], clases)
#     plt.xlabel("Predicción", fontsize=12)
#     plt.ylabel("Valor Real", fontsize=12)
#     plt.title("Matriz de Confusión", fontsize=14)

#     # Mostrar el gráfico
#     plt.show()



# # es la matriz de confusión pero hecho en gráfico de barras en vez de un cuadrado
# # import subprocess
# # subprocess.run("source /opt/homebrew/bin/thisroot.sh", executable='/bin/zsh')
# # subprocess.run("/bin/zsh -c 'source /opt/homebrew/bin/thisroot.sh'", shell=True)

# def plot_confusion_barras(matrix ,normalizado=True):
#     # import ROOT as root
#     # root.gROOT.LoadMacro("AtlasStyle.C")
#     # root.SetAtlasStyle("ATLAS");
#     # Configurar el color del fondo y de las barras
#     fondo_color = "#FFFFFF"
#     # colores_hue = {"ggF": "#54c9d1", "VBF": "#eca89a"}
#     # colores_hue = {"ggF": "#FF5733", "VBF": "#0DEE65"} # colores solidos
#     colores_hue = {"ggF": "#FFB3A2", "VBF": "#84F7B3"} # colores suaves
#     blanco = "#000000"

#     # import matplotlib
#     # matplotlib.font_manager._rebuild()
#     # matplotlib.font_manager.findSystemFonts()

#     """ import matplotlib.font_manager
#     matplotlib.font_manager._rebuild() """
    
#     # import matplotlib.font_manager as fm
#     # for font in fm.findSystemFonts(fontpaths=None, fontext='ttf'):
#     #     print(fm.FontProperties(fname=font).get_name())
    
#     # plt.rcParams['font.family'] = 'Open Sans'
    
#     """ import matplotlib.font_manager as fm

#     # Ruta al archivo .ttf de la fuente
#     ruta_fuente = '/Users/tomilee09/Downloads/Open_Sans/OpenSans-VariableFont_wdth,wght.ttf'

#     # Cargar la fuente
#     fuente_propia = fm.FontProperties(fname=ruta_fuente)
#     plt.rcParams['font.family'] = [fuente_propia.get_name()] """
    
#     """ import matplotlib.pyplot as plt
#     import matplotlib.font_manager as fm

#     # Recargar la caché de fuentes
#     font_files = fm.findSystemFonts(fontpaths=None, fontext='ttf') """

#     # Listar todas las fuentes disponibles
#     # for font in font_files:
#         # print(fm.FontProperties(fname=font).get_name())

#     """ # Ruta al archivo .ttf de la fuente
#     ruta_fuente = '/Users/tomilee09/Downloads/Open_Sans/OpenSans-VariableFont_wdth,wght.ttf'

#     # Cargar la fuente personalizada
#     fuente_propia = fm.FontProperties(fname=ruta_fuente)

#     # Obtener el nombre de la fuente para Matplotlib
#     nombre_fuente = fuente_propia.get_name()

#     print(f"Nombre de la fuente cargada: {nombre_fuente}")

#     # Configurar Matplotlib para usar la fuente personalizada
#     plt.rcParams['font.family'] = nombre_fuente """

#     # normalizo los datos de vbf y ggf
#     n_datos_vbf = matrix[0][0]+matrix[0][1]
#     n_datos_ggf = matrix[1][0]+matrix[1][1]
    
#     if normalizado == True:
#         datos = [matrix[1][1]/n_datos_ggf,matrix[1][0]/n_datos_ggf,
#                  matrix[0][1]/n_datos_vbf,matrix[0][0]/n_datos_vbf]

#     else:
#         datos = [matrix[1][1],matrix[1][0],
#                  matrix[0][1],matrix[0][0]]

#     # creo un dataframe para realizar el gráfico más facilmente con seaborn
#     matriz_graficar = {'normalized number of events':datos, # cambié el orden para estar de acuerdo con los otros gráficos
#                        'origin':["ggF", "ggF", "VBF", "VBF"],
#                        'classified as':["ggF", "VBF", "ggF", "VBF"],}
#     df_matriz = pd.DataFrame(matriz_graficar)

#     # realizo el gráfico
#     plt.figure(figsize=(8, 8)) # para que no se vea tan grande
#     # plt.figure(figsize=(5.2, 5.2)) # para que no se vea tan grande
#     ax = sns.barplot(data = df_matriz,
#                 x='classified as', 
#                 y ='normalized number of events',
#                 hue = "origin",
#                 palette=colores_hue
#                 )
    
#     if normalizado == False:
#         ax.set_ylabel("number of events")
    
#     # color del fondo
#     ax.set_facecolor(fondo_color)
#     plt.gcf().set_facecolor(fondo_color) 
    
#     # Cambiar el color del borde del gráfico
#     ax.spines['top'].set_edgecolor(blanco)
#     ax.spines['right'].set_edgecolor(blanco)
#     ax.spines['bottom'].set_edgecolor(blanco)
#     ax.spines['left'].set_edgecolor(blanco)
        
#     # Cambiar el color de las letras y números
#     color_letras_numeros = "#000000"
#     ax.tick_params(axis='both', colors=color_letras_numeros)
#     ax.xaxis.label.set_color(color_letras_numeros)
#     ax.yaxis.label.set_color(color_letras_numeros)
#     ax.title.set_color(color_letras_numeros)
    
#     # Ajustar el tamaño de los números en los ejes
#     tamanio_numeros_ejes = 17
#     ax.tick_params(axis='both', labelsize=tamanio_numeros_ejes)
    
#     # Ajustar el tamaño de las etiquetas de los ejes y el título
#     tamanio_etiquetas_ejes = 16
#     ax.xaxis.label.set_size(tamanio_etiquetas_ejes)
#     ax.yaxis.label.set_size(tamanio_etiquetas_ejes)
#     ax.title.set_size(tamanio_etiquetas_ejes)
    
#     # Agregar los valores encima de las barras
#     if normalizado == True:
#         i=0
#         for p in ax.patches:
#             if i==4 or i==5:
#                 pass
#             elif i == 0:
#                 ax.annotate(f'{p.get_height():.3f}', (p.get_x() + p.get_width() / 2., p.get_height()-0.1),
#                             ha='center', va='center', fontsize=16, color='black', xytext=(0, 10),
#                             textcoords='offset points')
#             else:
#                 ax.annotate(f'{p.get_height():.3f}', (p.get_x() + p.get_width() / 2., p.get_height()),
#                             ha='center', va='center', fontsize=16, color='black', xytext=(0, 10),
#                             textcoords='offset points')
#             i+=1
            
#     else:
#         for p in ax.patches:
#             value = p.get_height()
#             ax.annotate('{:,.0f}'.format(value), 
#                         (p.get_x() + p.get_width() / 2., p.get_height()),
#                         ha='center', va='center', fontsize=16, color='black', xytext=(0, 10),
#                         textcoords='offset points')
    
#     ax.legend(title="origin", loc="upper center", fontsize=16)

#     # plt.text(0.5, 0.5, 'ATLAS\nwork in progress', ha='center', va='center', 
#     #         fontsize=16, transform=ax.transAxes)



#     if _HAVE_ATLAS and ampl is not None:
#         ampl.draw_atlas_label(x=0, y=1.06, status="wip", simulation=True)

#     ax.xaxis.set_label_coords(0.6, -0.05)  # 0.5 es el centro horizontal, ajusta el vertical con -0.05 si es necesario
#     # ax.xaxis.set_label_coords(0.65, -0.05)  # 0.5 es el centro horizontal, ajusta el vertical con -0.05 si es necesario
#     # ax.xaxis.set_label_coords(0.5, -0.05)  # 0.5 es el centro horizontal, ajusta el vertical con -0.05 si es necesario

#     ax.set_ylim(0, 1)
    
#     plt.savefig("histograma_normalizado_2.svg", format="svg")
#     plt.savefig("histograma_normalizado_2.pdf", format="pdf")

#     plt.show()



# # busca las correlaciones más importantes con la variable seleccionada
# def correlaciones(df, variable):
#     correlation_matrix = df.corr()
#     target_correlations = correlation_matrix[variable].sort_values(ascending=False)
#     return target_correlations



# # grafica la correlación en los parámetros de un dataframe
# def plot_correlacion(df):
#     correlacion = df.corr()
#     # correlacion.style.background_gradient(cmap='coolwarm')
#     plt.figure(figsize=(10, 8))
#     sns.heatmap(correlacion, 
#                 annot=True, 
#                 cmap="coolwarm", 
#                 fmt=".2f", 
#                 square=True, 
#                 vmin=-1, 
#                 vmax=1,
#                 # annot_kws={"size": 12}
#                 )
#     # plt.matshow(correlacion)
#     plt.show()



# # hacer prueba de Kolmogorov-Smirnov
# # aparentemente sirve para ver si se sigue un tipo de distribución
# # es la resta entre las 2 distribuciones, así que si es alta significa que son muy diferentes
# # (en específico es la resta entre la acumulacion de las 2 distribuciones (las cumulative))
# from scipy.stats import kstest
# def prueba_ks(df, variable, tipo_distribucion_esperada):
#     datos = df[variable]

#     statistic, p_valor = kstest(datos, tipo_distribucion_esperada)

#     # Establece un nivel de significancia
#     alfa = 0.05

#     # Compara el p-valor con el nivel de significancia
#     if p_valor < alfa:
#         print(f"Se rechaza la hipótesis nula, p vale: {p_valor}. Los datos no siguen una distribución {tipo_distribucion_esperada}.")
#     else:
#         print(f"No se rechaza la hipótesis nula, p vale: {p_valor}. Los datos siguen una distribución {tipo_distribucion_esperada}.")




# # curva de ROC
# def plot_ROC(modelo, X_test, y_test):
#     y_predict = modelo.predict(X_test)
#     fpr, tpr, thresholds = roc_curve(y_test, y_predict)
#     roc_auc = auc(fpr, tpr)
#     display = RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=roc_auc)
#     display.plot(c = "red", label="ml") 
#     plt.plot([0, 1], c="blue", label="random")
#     plt.legend(loc="right")
#     plt.show() 
    





# # esto es un decorador para hacer lindo el gráfico
# def dar_estilo_plt(funcion):
#     def wrapper(*args, **kwargs):
#         # {"ggF": "#FF5733", "VBF": "#03ef62"}
#         fondo_color = "#05192d"
#         blanco = "#ffffff"
#         colores_hue = {"ggF": "#FF5733", "VBF": "#03ef62"}

#         fig, ax = funcion(*args, **kwargs)

#         # Personalizar el estilo del gráfico
#         fig.set_facecolor(fondo_color)
#         ax.set_facecolor(fondo_color)
#         ax.spines['top'].set_visible(False)
#         ax.spines['right'].set_visible(False)
#         ax.spines['bottom'].set_color(blanco)
#         ax.spines['left'].set_color(blanco)
#         ax.tick_params(axis='x', colors=blanco)
#         ax.tick_params(axis='y', colors=blanco)

#         plt.show()

#     return wrapper

# # Definimos el decorador
# def atlas_decorator(plot_func):
#     def wrapper(*args, **kwargs):
#         # Configuración del fondo y marcos
#         fig, ax = plt.subplots(figsize=(5.2, 5.2))
#         fig.patch.set_facecolor('#FFFFFF')  # Fondo de la figura
#         ax.set_facecolor('#FFFFFF')         # Fondo del gráfico
#         ax.spines['top'].set_edgecolor('#000000')
#         ax.spines['right'].set_edgecolor('#000000')
#         ax.spines['left'].set_edgecolor('#000000')
#         ax.spines['bottom'].set_edgecolor('#000000')
        
#         # Dibuja el texto de "ATLAS Simulation" si está disponible
#         if _HAVE_ATLAS and ampl is not None:
#             ampl.draw_atlas_label(x=0, y=1.06, status="wip", simulation=True, ax=ax)
        
#         # Llama a la función de trazado que pasa como argumento
#         plot_func(ax, *args, **kwargs)
        
#         # Muestra el gráfico
#         plt.show()
    
#     return wrapper

# @dar_estilo_plt
# def plot_cantidad_ggf_vbf(n_ggF, n_VBF):
#     fig, ax = plt.subplots(figsize=[5, 5])
#     plt.bar("ggF", n_ggF, label='Value 1', color='#FF5733', edgecolor='none')
#     plt.bar("VBF", n_VBF, label='Value 2', color='#03ef62', edgecolor='none')

#     plt.ylabel('number of events', color='white')
    
#     # Devolver fig, ax para que pueda ser personalizado por el decorador
#     return fig, ax



# # @dar_estilo_plt
# def plot_number_events_hist(modelo, X_test):
#     y_pred = modelo.predict(X_test)
#     fig, ax = plt.subplots(figsize=[8, 8])
#     if _HAVE_MPLHEP and hep is not None:
#         plt.style.use(hep.style.ATLAS)
#         hep.atlas.text(text='Simulation work in progress', loc=2)
#         hep.histplot(np.histogram(y_pred, bins=20), histtype='fill', density=True)
#     else:
#         ax.hist(y_pred, bins=20, edgecolor="black", color="#5b8ff9", alpha=0.6, density=True)
    
#     """ y_pred1 = modelo.predict(X_test.loc["samples/ggF/frvz_ggf_508886"]) # ggf liviano m = 0.05 GeV
#     ax.hist(
#         y_pred1,
#         bins=30,  # Puedes ajustar el número de bins según necesites
#         histtype='step',
#         linestyle='--',  # Línea punteada (_ _ _)
#         label="ggf m = 0.05GeV", density=True
#         )
    
#     y_pred1 = modelo.predict(X_test.loc["samples/ggF/frvz_ggf_508890"]) # ggf pesado m = 2GeV
#     ax.hist(
#         y_pred1,
#         bins=30,  # Puedes ajustar el número de bins según necesites
#         histtype='step',
#         linestyle='--',  # Línea punteada (_ _ _)
#         label="ggF m = 2GeV", density=True
#         ) """
    
#     y_pred1 = modelo.predict(X_test.loc["samples/ggF/frvz_ggf_508888"]) # ggf pesado m = 0.4GeV
#     ax.hist(
#         y_pred1,
#         bins=20,  # Puedes ajustar el número de bins según necesites
#         histtype='step',
#         linestyle='--',  # Línea punteada (_ _ _)
#         # color='#03ef62',  # Asignar un color de la lista
#         color='red',  # Asignar un color de la lista
#         linewidth=2,
#         label=f"ggF, $m_{{\\gamma_d}} = 0.4 \\, \\mathrm{{GeV}}$", 
#         density=True
#         )
    
#     y_pred1 = modelo.predict(X_test.loc["samples/VBF/frvz_vbf_500758"]) # VBF liviano m = 0.4GeV
#     ax.hist(
#         y_pred1,
#         bins=20,  # Puedes ajustar el número de bins según necesites
#         histtype='step',
#         linestyle='--',  # Línea punteada (_ _ _)
#         # color="red",  # Asignar un color de la lista
        
#     # # colores_hue = {"ggF": "#54c9d1", "VBF": "#eca89a"}
#     # # colores_hue = {"ggF": "#FF5733", "VBF": "#0DEE65"} # colores solidos
#     # colores_hue = {"ggF": "#FFB3A2", "VBF": "#84F7B3"} # colores suaves
    
#         # color="#0DDA27",  # Asignar un color de la lista#0BC727
#         color="#0BC727",  # Asignar un color de la lista
#         linewidth=2,
#         label=f"VBF, $m_{{\\gamma_d}} = 0.4 \\, \\mathrm{{GeV}}$", density=True
#         )
# #     color='#FF5733'
# # color='#03ef62'
#     """ y_pred1 = modelo.predict(X_test.loc["samples/VBF/frvz_vbf_500764"]) # VBF pesado m = 15
#     ax.hist(
#         y_pred1,
#         bins=30,  # Puedes ajustar el número de bins según necesites
#         histtype='step',
#         linestyle='--',  # Línea punteada (_ _ _)
#         label="VBF m = 15GeV", density=True
#         ) """
    
#     ax.set_yscale('log')
#     # plt.ylabel('number of events', color='white')
#     plt.ylabel('normalized events per unit area')
#     # plt.ylabel('number of events')
#     # plt.xlabel('probability of VBF', color='white')
#     # plt.xlabel('probability of VBF')
#     plt.xlabel('VBF Tagger Score')
#     plt.legend(loc="upper right")
    
#     tamanio_etiquetas_ejes = 16
#     ax.xaxis.label.set_size(tamanio_etiquetas_ejes)
#     ax.yaxis.label.set_size(tamanio_etiquetas_ejes)
#     ax.title.set_size(tamanio_etiquetas_ejes)
    
#     # Guardar el gráfico en formato SVG y PDF
#     plt.savefig("histograma_normalizado.svg", format="svg")
#     plt.savefig("histograma_normalizado.pdf", format="pdf")
    
#     return fig, ax




# from sklearn.decomposition import PCA
# from sklearn.preprocessing import StandardScaler
# from matplotlib.colors import LinearSegmentedColormap
# # from matplotlib.cm import register_cmap
# import matplotlib.pyplot as plt
# import seaborn as sns
# import pandas as pd

# # Decorador para personalizar el estilo del gráfico
# def dar_estilo_sns(func):
#     def wrapper(*args, **kwargs):
#         # Configuración del estilo del gráfico
#         fondo_color = "#05192d"
#         blanco = "#ffffff"
#         colores_hue = {"ggF": "#FF5733", "VBF": "#03ef62"}

#         # Llamar a la función decorada con los argumentos y argumentos de palabra clave
#         fig, ax = func(*args, **kwargs)

#         # Personalizar el estilo del gráfico
#         ax.set_facecolor(fondo_color)
#         plt.gcf().set_facecolor(fondo_color)
#         ax.spines['top'].set_edgecolor(fondo_color)
#         ax.spines['right'].set_edgecolor(fondo_color)
#         ax.spines['bottom'].set_edgecolor(blanco)
#         ax.spines['left'].set_edgecolor(blanco)

#         color_letras_numeros = "#ffffff"
#         ax.tick_params(axis='both', colors=color_letras_numeros)
#         ax.xaxis.label.set_color(color_letras_numeros)
#         ax.yaxis.label.set_color(color_letras_numeros)
#         ax.title.set_color(color_letras_numeros)

#         tamanio_numeros_ejes = 12
#         ax.tick_params(axis='both', labelsize=tamanio_numeros_ejes)

#         tamanio_etiquetas_ejes = 12
#         ax.xaxis.label.set_size(tamanio_etiquetas_ejes)
#         ax.yaxis.label.set_size(tamanio_etiquetas_ejes)
#         ax.title.set_size(tamanio_etiquetas_ejes)

#         plt.show()

#     return wrapper

# # Plot básico
# @dar_estilo_sns
# def plot_pca_2D(model, df_X, df_y):
#     pos = [0.0, 1.0]
#     ggF = "#FF5733"
#     VBF = "#03ef62"
#     colors = [ggF, VBF]
#     cmap = LinearSegmentedColormap.from_list("", list(zip(pos, colors)))
#     try:
#         pass
#         # register_cmap("cmap_presentacion", cmap)
#     except:
#         pass

#     scaler = StandardScaler()
#     x_scaled = scaler.fit_transform(df_X)

#     pca = PCA(n_components=2)
#     x_pca = pca.fit_transform(x_scaled)

#     df_plot = pd.DataFrame()
#     df_plot["x"] = x_pca[:, 0]
#     df_plot["y"] = x_pca[:, 1]
#     df_plot["color"] = df_y.to_numpy()

#     custom_palette = sns.color_palette([ggF, VBF])
#     cmap_custom = LinearSegmentedColormap.from_list('custom_palette', [ggF, VBF])

#     plt.figure(figsize=[5, 5])

#     ax = sns.scatterplot(data=df_plot,
#                          x="x",
#                          y="y",
#                          hue="color",
#                          palette=custom_palette,
#                         #  palette=sns.color_palette('cmap_presentacion', as_cmap = True), 
#                          alpha=0.1,
#                          linewidth=0)

#     return plt.gcf(), ax

# # @dar_estilo_sns
# def graficar_datos(df, valor, color):
#     plt.figure(figsize=[8, 8])
#     colores_hue = {"ggF": "#FF5733", "VBF": "#03ef62"}
#     ax = sns.histplot(data=df, 
#                       x=valor, 
#                       bins=20,
#                       hue=color, 
#                       palette=['#FF5733', '#03ef62'], 
#                       element='step', 
#                       multiple='layer',
#                       stat="density", 
#                       common_norm=False)
#     plt.savefig(f'histograma_normalizado_3_{valor}.pdf', format="pdf")
#     return plt.gcf(), ax

# def graficar_todos_datos(df, color):
#     for valor in df.columns:
#         print(valor)
#         if valor != 'origin_VBF' and valor != 'prediccion':
#             df_plot = df[(df[valor] > df[valor].quantile(0.005)) & (df[valor] < df[valor].quantile(0.995))]
            
            
#         graficar_datos(df_plot, valor, color)





import numpy as np
import pandas as pd
import awkward as ak

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.pylab import rcParams

import seaborn as sns

from scipy.stats import kstest

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    RocCurveDisplay,
    roc_curve,
    auc,
)
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from xgboost import plot_tree


# =========================================================
# Configuración para plots pairwise y etiquetas LaTeX
# =========================================================
_PAIRWISE_RC = {
    "figure.dpi": 140,
    "savefig.dpi": 200,
    "font.size": 13,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
}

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


# =========================================================
# Utilidades geométricas y pairwise
# =========================================================
def _delta_phi(phi1, phi2):
    d = phi1 - phi2
    return (d + np.pi) % (2 * np.pi) - np.pi


def _to_numpy_padded(arr, max_particles):
    """
    Pad/clip y rellena None con 0; robusto a arrays 1D o ya densos.
    """
    a = ak.Array(arr)
    try:
        a = ak.pad_none(a, max_particles, axis=0, clip=True)
    except Exception:
        a = ak.pad_none(a, max_particles, axis=1, clip=True)
    a = ak.fill_none(a, 0)
    return ak.to_numpy(a)


def pairwise_vars_from_jet(jet, max_particles=64, eps=1e-8):
    """
    Calcula variables pairwise para un solo jet.
    Campos requeridos: part_px, part_py, part_pz, part_energy.
    Retorna dict con arrays 1D para dR, log_kT, z, log_m2.
    """
    px = _to_numpy_padded(jet["part_px"], max_particles)
    py = _to_numpy_padded(jet["part_py"], max_particles)
    pz = _to_numpy_padded(jet["part_pz"], max_particles)
    E = _to_numpy_padded(jet["part_energy"], max_particles)

    pt = np.sqrt(np.maximum(px * px + py * py, eps))
    phi = np.arctan2(py, px)
    eta = 0.5 * np.log(np.maximum(E + pz, eps) / np.maximum(E - pz, eps))

    eta_i = eta[:, None]
    eta_j = eta[None, :]
    phi_i = phi[:, None]
    phi_j = phi[None, :]
    dphi = _delta_phi(phi_i, phi_j)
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
    Junta variables pairwise de muchos jets (opcional filtro por clase).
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
    Histogramas de dR/log_kT/z/log_m2 con estilo sencillo.
    """
    rc_backup = plt.rcParams.copy()
    plt.rcParams.update(_PAIRWISE_RC)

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
    plt.rcParams.update(rc_backup)


# =========================================================
# Métricas clásicas: precisión, matriz de confusión, ROC
# =========================================================
def grafico_decisiones(modelo):
    """Grafica las decisiones del árbol de XGBoost."""
    rcParams["figure.figsize"] = (200, 500)
    plot_tree(modelo)
    plt.show()


def precision(modelo, X_test, y_test):
    """Imprime la precisión del modelo (accuracy)."""
    y_pred = modelo.predict(X_test)
    y_pred = y_pred > 0.5
    acc = accuracy_score(y_test, y_pred)
    print(f"Precisión del modelo: {acc * 100:.2f}%")


def confusion(y_test, y_pred, weight=""):
    """
    Devuelve la matriz de confusión en el formato:

                     Pred Pos   Pred Neg
    Actual Pos          TP         FN
    Actual Neg          FP         TN
    """
    if isinstance(weight, str):
        m = confusion_matrix(y_test, y_pred)
    else:
        m = confusion_matrix(y_test, y_pred, sample_weight=weight)
    matriz = [[m[1][1], m[1][0]], [m[0][1], m[0][0]]]
    return matriz


def plot_matriz(matrix, porcentaje=False, normalizado=False):
    """
    Gráfico tipo imagen de la matriz de confusión.
    Si normalizado=True, normaliza por fila (clase real).
    """
    clases = ["VBF", "ggF"]

    if normalizado:
        n_datos_vbf = matrix[0][0] + matrix[0][1]
        n_datos_ggf = matrix[1][0] + matrix[1][1]
        matriz_confusion = [
            [matrix[0][0] / n_datos_vbf, matrix[0][1] / n_datos_vbf],
            [matrix[1][0] / n_datos_ggf, matrix[1][1] / n_datos_ggf],
        ]
    else:
        matriz_confusion = matrix

    plt.figure(figsize=(6, 6))
    plt.matshow(matriz_confusion, cmap="Blues", fignum=1)

    for i in range(2):
        for j in range(2):
            valor = matriz_confusion[i][j]
            if porcentaje and normalizado:
                texto = f"{valor*100:.1f}%"
            else:
                texto = np.format_float_scientific(valor, precision=3)
            plt.text(
                j,
                i,
                texto,
                ha="center",
                va="center",
                fontsize=14,
                color="r",
            )

    plt.xticks([0, 1], clases)
    plt.yticks([0, 1], clases)
    plt.xlabel("Predicción", fontsize=12)
    plt.ylabel("Valor Real", fontsize=12)
    plt.title("Matriz de Confusión", fontsize=14)
    plt.show()


def plot_confusion_barras(matrix, normalizado=True):
    """
    Representación de la matriz de confusión con barras (seaborn).
    Orden: [ggF→ggF, ggF→VBF, VBF→ggF, VBF→VBF]
    """
    fondo_color = "#FFFFFF"
    colores_hue = {"ggF": "#FFB3A2", "VBF": "#84F7B3"}
    negro = "#000000"

    n_datos_vbf = matrix[0][0] + matrix[0][1]
    n_datos_ggf = matrix[1][0] + matrix[1][1]

    if normalizado:
        datos = [
            matrix[1][1] / n_datos_ggf,
            matrix[1][0] / n_datos_ggf,
            matrix[0][1] / n_datos_vbf,
            matrix[0][0] / n_datos_vbf,
        ]
    else:
        datos = [matrix[1][1], matrix[1][0], matrix[0][1], matrix[0][0]]

    matriz_graficar = {
        "normalized number of events": datos,
        "origin": ["ggF", "ggF", "VBF", "VBF"],
        "classified as": ["ggF", "VBF", "ggF", "VBF"],
    }
    df_matriz = pd.DataFrame(matriz_graficar)

    plt.figure(figsize=(8, 8))
    ax = sns.barplot(
        data=df_matriz,
        x="classified as",
        y="normalized number of events",
        hue="origin",
        palette=colores_hue,
    )

    if not normalizado:
        ax.set_ylabel("number of events")
    else:
        ax.set_ylabel("normalized number of events")

    # Estilo del fondo y bordes
    ax.set_facecolor(fondo_color)
    plt.gcf().set_facecolor(fondo_color)

    for spine in ["top", "right", "bottom", "left"]:
        ax.spines[spine].set_edgecolor(negro)

    color_letras_numeros = "#000000"
    ax.tick_params(axis="both", colors=color_letras_numeros)
    ax.xaxis.label.set_color(color_letras_numeros)
    ax.yaxis.label.set_color(color_letras_numeros)
    ax.title.set_color(color_letras_numeros)

    tamanio_numeros_ejes = 17
    ax.tick_params(axis="both", labelsize=tamanio_numeros_ejes)

    tamanio_etiquetas_ejes = 16
    ax.xaxis.label.set_size(tamanio_etiquetas_ejes)
    ax.yaxis.label.set_size(tamanio_etiquetas_ejes)
    ax.title.set_size(tamanio_etiquetas_ejes)

    # Agregar valores encima de las barras
    if normalizado:
        for i, p in enumerate(ax.patches):
            valor = p.get_height()
            # pequeño ajuste en el primer valor (por gusto estético)
            y_pos = valor - 0.1 if i == 0 else valor
            ax.annotate(
                f"{valor:.3f}",
                (p.get_x() + p.get_width() / 2.0, y_pos),
                ha="center",
                va="center",
                fontsize=16,
                color="black",
                xytext=(0, 10),
                textcoords="offset points",
            )
    else:
        for p in ax.patches:
            valor = p.get_height()
            ax.annotate(
                f"{valor:,.0f}",
                (p.get_x() + p.get_width() / 2.0, valor),
                ha="center",
                va="center",
                fontsize=16,
                color="black",
                xytext=(0, 10),
                textcoords="offset points",
            )

    ax.legend(title="origin", loc="upper center", fontsize=16)
    ax.xaxis.set_label_coords(0.6, -0.05)
    ax.set_ylim(0, 1)

    plt.savefig("histograma_normalizado_2.svg", format="svg")
    plt.savefig("histograma_normalizado_2.pdf", format="pdf")
    plt.show()


def plot_ROC(modelo, X_test, y_test):
    """Curva ROC del modelo."""
    y_predict = modelo.predict(X_test)
    fpr, tpr, thresholds = roc_curve(y_test, y_predict)
    roc_auc = auc(fpr, tpr)
    display = RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=roc_auc)
    display.plot(c="red", label="ml")
    plt.plot([0, 1], [0, 1], c="blue", label="random")
    plt.legend(loc="right")
    plt.show()


# =========================================================
# Decoradores de estilo Matplotlib / Seaborn
# =========================================================
def dar_estilo_plt(funcion):
    """Decorador para aplicar un estilo oscuro sencillo a un plot (plt)."""

    def wrapper(*args, **kwargs):
        fondo_color = "#05192d"
        blanco = "#ffffff"

        fig, ax = funcion(*args, **kwargs)

        fig.set_facecolor(fondo_color)
        ax.set_facecolor(fondo_color)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color(blanco)
        ax.spines["left"].set_color(blanco)
        ax.tick_params(axis="x", colors=blanco)
        ax.tick_params(axis="y", colors=blanco)

        plt.show()

    return wrapper


def atlas_decorator(plot_func):
    """
    Decorador para aplicar estilo de figura con bordes negros
    y, si está disponible, etiqueta ATLAS.
    """

    def wrapper(*args, **kwargs):
        fig, ax = plt.subplots(figsize=(5.2, 5.2))
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")

        for spine in ["top", "right", "left", "bottom"]:
            ax.spines[spine].set_edgecolor("#000000")

        if _HAVE_ATLAS and ampl is not None:
            ampl.draw_atlas_label(x=0, y=1.06, status="wip", simulation=True, ax=ax)

        plot_func(ax, *args, **kwargs)

        plt.show()

    return wrapper


# =========================================================
# Plots específicos (conteos, score del tagger)
# =========================================================
@dar_estilo_plt
def plot_cantidad_ggf_vbf(n_ggF, n_VBF):
    fig, ax = plt.subplots(figsize=[5, 5])
    plt.bar("ggF", n_ggF, label="ggF", color="#FF5733", edgecolor="none")
    plt.bar("VBF", n_VBF, label="VBF", color="#03ef62", edgecolor="none")
    plt.ylabel("number of events", color="white")
    return fig, ax


def plot_number_events_hist(modelo, X_test):
    """
    Histograma del score del modelo + overlays para muestras específicas.
    Guarda en SVG y PDF.
    """
    y_pred = modelo.predict(X_test)
    fig, ax = plt.subplots(figsize=[8, 8])


    ax.hist(
        y_pred,
        bins=20,
        edgecolor="black",
        color="#5b8ff9",
        alpha=0.6,
        density=True,
    )

    # ggF pesado m = 0.4 GeV
    y_pred1 = modelo.predict(X_test.loc["samples/ggF/frvz_ggf_508888"])
    ax.hist(
        y_pred1,
        bins=20,
        histtype="step",
        linestyle="--",
        color="red",
        linewidth=2,
        label=r"ggF, $m_{\gamma_d} = 0.4 \,\mathrm{GeV}$",
        density=True,
    )

    # VBF liviano m = 0.4 GeV
    y_pred1 = modelo.predict(X_test.loc["samples/VBF/frvz_vbf_500758"])
    ax.hist(
        y_pred1,
        bins=20,
        histtype="step",
        linestyle="--",
        color="#0BC727",
        linewidth=2,
        label=r"VBF, $m_{\gamma_d} = 0.4 \,\mathrm{GeV}$",
        density=True,
    )

    ax.set_yscale("log")
    plt.ylabel("normalized events per unit area")
    plt.xlabel("VBF Tagger Score")
    plt.legend(loc="upper right")

    tamanio_etiquetas_ejes = 16
    ax.xaxis.label.set_size(tamanio_etiquetas_ejes)
    ax.yaxis.label.set_size(tamanio_etiquetas_ejes)
    ax.title.set_size(tamanio_etiquetas_ejes)

    plt.savefig("histograma_normalizado.svg", format="svg")
    plt.savefig("histograma_normalizado.pdf", format="pdf")

    return fig, ax


# =========================================================
# Correlaciones, heatmaps y prueba KS
# =========================================================
def correlaciones(df, variable):
    """Devuelve correlaciones de todas las columnas con 'variable'."""
    correlation_matrix = df.corr()
    target_correlations = correlation_matrix[variable].sort_values(ascending=False)
    return target_correlations


def plot_correlacion(df):
    """Heatmap de correlación de un DataFrame."""
    correlacion = df.corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        correlacion,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        square=True,
        vmin=-1,
        vmax=1,
    )
    plt.show()


def prueba_ks(df, variable, tipo_distribucion_esperada):
    """
    Prueba de Kolmogorov-Smirnov para ver si los datos siguen
    la distribución especificada por 'tipo_distribucion_esperada'.
    """
    datos = df[variable]
    statistic, p_valor = kstest(datos, tipo_distribucion_esperada)

    alfa = 0.05
    if p_valor < alfa:
        print(
            f"Se rechaza la hipótesis nula, p vale: {p_valor}. "
            f"Los datos no siguen una distribución {tipo_distribucion_esperada}."
        )
    else:
        print(
            f"No se rechaza la hipótesis nula, p vale: {p_valor}. "
            f"Los datos siguen una distribución {tipo_distribucion_esperada}."
        )


# =========================================================
# PCA y visualización con Seaborn
# =========================================================
def dar_estilo_sns(func):
    """Decorador para aplicar estilo oscuro a gráficos de seaborn."""

    def wrapper(*args, **kwargs):
        fondo_color = "#05192d"
        blanco = "#ffffff"

        fig, ax = func(*args, **kwargs)

        ax.set_facecolor(fondo_color)
        plt.gcf().set_facecolor(fondo_color)
        ax.spines["top"].set_edgecolor(fondo_color)
        ax.spines["right"].set_edgecolor(fondo_color)
        ax.spines["bottom"].set_edgecolor(blanco)
        ax.spines["left"].set_edgecolor(blanco)

        color_letras_numeros = "#ffffff"
        ax.tick_params(axis="both", colors=color_letras_numeros)
        ax.xaxis.label.set_color(color_letras_numeros)
        ax.yaxis.label.set_color(color_letras_numeros)
        ax.title.set_color(color_letras_numeros)

        tamanio_numeros_ejes = 12
        ax.tick_params(axis="both", labelsize=tamanio_numeros_ejes)

        tamanio_etiquetas_ejes = 12
        ax.xaxis.label.set_size(tamanio_etiquetas_ejes)
        ax.yaxis.label.set_size(tamanio_etiquetas_ejes)
        ax.title.set_size(tamanio_etiquetas_ejes)

        plt.show()

    return wrapper


@dar_estilo_sns
def plot_pca_2D(model, df_X, df_y):
    """
    Proyección PCA 2D de df_X, coloreando por df_y (ggF/VBF).
    """
    ggF = "#FF5733"
    VBF = "#03ef62"
    pos = [0.0, 1.0]
    colors = [ggF, VBF]
    cmap = LinearSegmentedColormap.from_list("", list(zip(pos, colors)))

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df_X)

    pca = PCA(n_components=2)
    x_pca = pca.fit_transform(x_scaled)

    df_plot = pd.DataFrame()
    df_plot["x"] = x_pca[:, 0]
    df_plot["y"] = x_pca[:, 1]
    df_plot["color"] = df_y.to_numpy()

    custom_palette = sns.color_palette([ggF, VBF])

    plt.figure(figsize=[5, 5])
    ax = sns.scatterplot(
        data=df_plot,
        x="x",
        y="y",
        hue="color",
        palette=custom_palette,
        alpha=0.1,
        linewidth=0,
    )

    return plt.gcf(), ax


# =========================================================
# Histogramas por variable
# =========================================================
def graficar_datos(df, valor, color):
    """
    Histograma de una variable 'valor' separando por 'color'.
    Guarda el PDF con nombre histograma_normalizado_3_{valor}.pdf
    """
    plt.figure(figsize=[8, 8])
    ax = sns.histplot(
        data=df,
        x=valor,
        bins=20,
        hue=color,
        palette=["#FF5733", "#03ef62"],
        element="step",
        multiple="layer",
        stat="density",
        common_norm=False,
    )
    plt.savefig(f"histograma_normalizado_3_{valor}.pdf", format="pdf")
    return plt.gcf(), ax


def graficar_todos_datos(df, color):
    """
    Hace histogramas para todas las columnas del DataFrame (excepto algunas),
    recortando colas al 0.5% y 99.5%.
    """
    for valor in df.columns:
        if valor in ("origin_VBF", "prediccion"):
            continue

        df_plot = df[
            (df[valor] > df[valor].quantile(0.005))
            & (df[valor] < df[valor].quantile(0.995))
        ]

        print(valor)
        graficar_datos(df_plot, valor, color)