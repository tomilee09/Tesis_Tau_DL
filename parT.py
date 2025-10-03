###################################################################################################
###################### IMPORTAR ###################################################################
###################################################################################################

# /usr/bin/python3 -m pip install xxhash

# dataframes 
import numpy as np
import pandas as pd
# import polars as pd
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
import os

# cargar archivos
import uproot
from tqdm import tqdm # sirve para ver la linea de carga al cargar los archivos
import sys
import yaml

# gráficos
import matplotlib.pyplot as plt
import seaborn as sns

# graficar el arbol de desiciones del modelo, rcparams es para que se vea HD
from matplotlib.pylab import rcParams

# medir que tan bueno es el modelo
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# encontrar mejor modelo (validacion)
from sklearn.model_selection import GridSearchCV, cross_validate, cross_val_score

# ver la prueba de ks
from scipy.stats import kstest

# !source /opt/homebrew/bin/thisroot.sh
# !source $(brew --prefix root)/bin/thisroot.sh 
# # funciones creadas
from lectura import *
# from formulas import *
# from cortes import *
# from graficar import *
# from machine_learning import *
# from metricas import *

# para poner atlas wip en los gráficos
# import atlas_mpl_style as ampl




###################################################################################################
###################### CARGAR #####################################################################
###################################################################################################



# # cargar archivo yaml
# path = "/user/j/jyanez/desktop/parT/data/"
# data_yaml = read_data_yaml('parametros_parT.yaml')      #Parámetros del calo

# HToBB = data_yaml['HToBB'].values()
# HToCC = data_yaml['HToCC'].values()
# HToGG = data_yaml['HToGG'].values()
# HToWW2Q1L = data_yaml['HToWW2Q1L'].values()
# HToWW4Q = data_yaml['HToWW4Q'].values()
# TTBar = data_yaml['TTBar'].values()
# TTBarLep = data_yaml['TTBarLep'].values()
# WToQQ = data_yaml['WToQQ'].values()
# ZJetsToNuNu = data_yaml['ZJetsToNuNu'].values()
# ZToQQ = data_yaml['ZToQQ'].values()

# # de data_yaml obtenemos las escalas de las variables
# variables = data_yaml['variables']

# ########################################################
# ############# LECTURA DATOS ROOT FILES #################
# ########################################################
# names_data = [
#     HToBB,
#     HToCC,
#     HToGG,
#     HToWW2Q1L,
#     HToWW4Q,
#     TTBar,
#     TTBarLep,
#     WToQQ,
#     ZJetsToNuNu,
#     ZToQQ,
# ]

# ak_all = read_datasets(names_data, variables, scales, path)
# print(df_all)
# valores_unicos = df_all["origin"].unique()
# print(valores_unicos)



# ########################################################
# ############### DEFINICION DEL MODELO ##################
# ########################################################

# -----------------------------------------------------------------------------
# parT.py
import torch
import torch.nn as nn
import math
import numpy as np
import awkward as ak
import os

os.environ['OMP_NUM_THREADS'] = '1'
torch.backends.mps.enabled = False
device = torch.device('cpu')

############################################
#       Funciones de Utilidad              #
############################################

def delta_phi(a, b):
    """Calcula la diferencia de ángulo azimutal en el rango [-pi, pi]."""
    return (a - b + math.pi) % (2*math.pi) - math.pi

def delta_r2(eta1, phi1, eta2, phi2):
    """Calcula el cuadrado de la separación angular entre dos partículas."""
    return (eta1 - eta2)**2 + delta_phi(phi1, phi2)**2

# def compute_pairwise_features(x, eps=1e-8):
#     """
#     Calcula 4 features pairwise a partir del 4‑vector (px, py, pz, E) de cada partícula.
#     Se espera que x tenga forma [batch, N, 4].
    
#     Features calculadas:
#       - lndelta: log(∆R)
#       - lnkt: log(min(pT_i, pT_j) * ∆R)
#       - lnz: log(min(pT_i, pT_j) / (pT_i+pT_j))
#       - lnm2: log(invariant mass squared)
    
#     Devuelve: tensor de forma [batch, N, N, 4]
#     """
#     # Separar las componentes
#     px, py, pz, E = x.split(1, dim=2)
#     pt = torch.sqrt(px.square() + py.square() + eps)
    
#     # Calcular rapididad (rap) y ángulo (phi)
#     rap = 0.5 * torch.log((E + pz).clamp(min=eps) / (E - pz).clamp(min=eps))
#     phi = torch.atan2(py, px)
    
#     # Expandir dimensiones para calcular diferencias pairwise
#     rap_i = rap.unsqueeze(2)   # [batch, N, 1, 1]
#     rap_j = rap.unsqueeze(1)   # [batch, 1, N, 1]
#     phi_i = phi.unsqueeze(2)
#     phi_j = phi.unsqueeze(1)
    
#     delta_rap = rap_i - rap_j
#     delta_phi_ = delta_phi(phi_i, phi_j)
#     delta_r = torch.sqrt(delta_rap.square() + delta_phi_.square() + eps)
#     lndelta = torch.log(delta_r + eps).unsqueeze(-1)  # [batch, N, N, 1]
    
#     pt_i = pt.unsqueeze(2)
#     pt_j = pt.unsqueeze(1)
#     pt_min = torch.minimum(pt_i, pt_j)
#     lnkt = torch.log(pt_min * delta_r + eps).unsqueeze(-1)
    
#     z = pt_min / (pt_i + pt_j + eps)
#     lnz = torch.log(z + eps).unsqueeze(-1)
    
#     E_i = E.unsqueeze(2)
#     E_j = E.unsqueeze(1)
#     p_i = x[:, :, :3].unsqueeze(2)  # [batch, N, 1, 3]
#     p_j = x[:, :, :3].unsqueeze(1)  # [batch, 1, N, 3]
#     E_sum = E_i + E_j
#     p_sum = p_i + p_j
#     m2 = E_sum.square() - p_sum.square().sum(dim=-1, keepdim=True)
#     lnm2 = torch.log(m2.clamp(min=eps)).unsqueeze(-1)
    
#     pair_feats = torch.cat((lndelta, lnkt, lnz, lnm2), dim=-1)
#     return pair_feats

def compute_pairwise_features(x, eps=1e-8):
    """
    Calcula 4 features pairwise a partir del 4‑vector (px, py, pz, E) de cada partícula.
    Se espera que x tenga forma [batch, N, 4].
    
    Calcula:
      - lndelta: log(∆R)
      - lnkt: log(min(pT_i, pT_j) * ∆R)
      - lnz: log(min(pT_i, pT_j) / (pT_i+pT_j))
      - lnm2: log(invariant mass squared)
    
    Devuelve: tensor de forma [batch, N, N, 4]
    """
    # Separar las componentes
    px, py, pz, E = x.split(1, dim=2)  # cada uno: [batch, N, 1]
    pt = torch.sqrt(px.square() + py.square() + eps)  # [batch, N, 1]
    
    # Calcular rapididad y ángulo
    rap = 0.5 * torch.log((E + pz).clamp(min=eps) / (E - pz).clamp(min=eps))
    phi = torch.atan2(py, px)
    
    # Expandir para diferencias pairwise: se obtienen tensores de forma [batch, N, N, 1]
    rap_i = rap.unsqueeze(2)   # [batch, N, 1, 1]
    rap_j = rap.unsqueeze(1)   # [batch, 1, N, 1]
    phi_i = phi.unsqueeze(2)
    phi_j = phi.unsqueeze(1)
    
    delta_rap = rap_i - rap_j  # [batch, N, N, 1]
    delta_phi_ = delta_phi(phi_i, phi_j)  # [batch, N, N, 1]
    delta_r = torch.sqrt(delta_rap.square() + delta_phi_.square() + eps)  # [batch, N, N, 1]
    
    # Sin unsqueeze: se mantiene la última dimensión como 1
    lndelta = torch.log(delta_r + eps)      # [batch, N, N, 1]
    
    pt_i = pt.unsqueeze(2)  # [batch, N, 1, 1]
    pt_j = pt.unsqueeze(1)  # [batch, 1, N, 1]
    pt_min = torch.minimum(pt_i, pt_j)  # [batch, N, N, 1]
    lnkt = torch.log(pt_min * delta_r + eps)  # [batch, N, N, 1]
    
    z = pt_min / (pt_i + pt_j + eps)  # [batch, N, N, 1]
    lnz = torch.log(z + eps)          # [batch, N, N, 1]
    
    E_i = E.unsqueeze(2)  # [batch, N, 1, 1]
    E_j = E.unsqueeze(1)  # [batch, 1, N, 1]
    p_i = x[:, :, :3].unsqueeze(2)  # [batch, N, 1, 3]
    p_j = x[:, :, :3].unsqueeze(1)  # [batch, 1, N, 3]
    E_sum = E_i + E_j  # [batch, N, N, 1]
    p_sum = p_i + p_j  # [batch, N, N, 3]
    m2 = E_sum.square() - p_sum.square().sum(dim=-1, keepdim=True)  # [batch, N, N, 1]
    lnm2 = torch.log(m2.clamp(min=eps))  # [batch, N, N, 1]
    
    # Concatenar las 4 features a lo largo de la última dimensión, dando [batch, N, N, 4]
    pair_feats = torch.cat((lndelta, lnkt, lnz, lnm2), dim=-1)
    return pair_feats

############################################
#      Componentes del Transformer         #
############################################

class ParticleMultiHeadAttention(nn.Module):
    """
    Atención multi-cabeza modificada (P-MHA) que incorpora un bias derivado
    de las features pairwise.
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model debe ser divisible por num_heads"
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        self.Wo = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor = None, mask: torch.Tensor = None):
        batch_size = q.size(0)
        Q = self.Wq(q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1,2)
        K = self.Wk(k).view(batch_size, -1, self.num_heads, self.d_k).transpose(1,2)
        V = self.Wv(v).view(batch_size, -1, self.num_heads, self.d_k).transpose(1,2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if bias is not None:
            scores = scores + bias
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, V)
        context = context.transpose(1,2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        return self.Wo(context)

class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class ParticleAttentionBlock(nn.Module):
    """
    Bloque de atención para partículas (Particle Attention Block).
    Actualiza las representaciones de cada partícula usando P-MHA (con bias) y una red FFN.
    """
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn = ParticleMultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
    
    def forward(self, x: torch.Tensor, bias: torch.Tensor = None, mask: torch.Tensor = None):
        attn_out = self.attn(x, x, x, bias=bias, mask=mask)
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x

class ClassAttentionBlock(nn.Module):
    """
    Bloque de atención de clase (Class Attention Block).
    Permite que un token de clase (cls_token) atienda a las representaciones de las partículas.
    """
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
    
    def forward(self, cls_token: torch.Tensor, x: torch.Tensor, mask: torch.Tensor = None):
        attn_out, _ = self.attn(cls_token, x, x, key_padding_mask=mask)
        cls_token = self.norm1(cls_token + attn_out)
        ffn_out = self.ffn(cls_token)
        cls_token = self.norm2(cls_token + ffn_out)
        return cls_token

############################################
#   Clase ParticleTransformer Integrada    #
############################################

class ParticleTransformer(nn.Module):
    """
    Particle Transformer (ParT) para jet tagging a nivel de partículas.
    
    Input:
      Un tensor [batch, N, input_dim] donde:
         - N es el número de partículas (paddeadas a un número fijo, ej. 128)
         - input_dim es el número de variables por partícula.
           **IMPORTANTE:** Las primeras 4 columnas deben corresponder al 4‑vector:
             (part_px, part_py, part_pz, part_energy). Se usarán para calcular las features pairwise.
             Las columnas adicionales (por ejemplo, part_deta, part_dphi) se usan para el embedding general.
    
    Proceso:
      1. Cada partícula se embebe mediante un MLP (3 capas).
      2. Se calculan features pairwise a partir de las primeras 4 variables para obtener un bias para la atención (P-MHA).
      3. Se aplican múltiples ParticleAttentionBlocks para actualizar la representación de las partículas.
      4. Se incorpora un token de clase learnable (cls_token) que, mediante ClassAttentionBlocks, extrae la representación global del jet.
      5. La salida del token de clase se normaliza y se pasa por una capa final para obtener los logits.
    """
    def __init__(self, input_dim: int, num_classes: int,
                 d_model: int = 128, num_heads: int = 8,
                 num_particle_layers: int = 8, num_class_layers: int = 2,
                 d_ff: int = 512, dropout: float = 0.1, num_pair_features: int = 4):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Linear(128, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Linear(512, d_model)
        )
        self.pair_bias_proj = nn.Sequential(
            nn.Conv1d(num_pair_features, num_heads, kernel_size=1),
            nn.ReLU()
        )
        self.particle_blocks = nn.ModuleList([
            ParticleAttentionBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_particle_layers)
        ])
        self.class_blocks = nn.ModuleList([
            ClassAttentionBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_class_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, num_classes)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
    
    def forward(self, x: torch.Tensor):
        # x: [batch, N, input_dim]
        x_emb = self.embed(x)  # [batch, N, d_model]
        # Se calculan las features pairwise usando las primeras 4 variables (4‑vector)
        pair_feats = compute_pairwise_features(x[:, :, :4])  # [batch, N, N, num_pair_features]
        shape = pair_feats.shape  # [batch, N, N, num_pair_features]
        batch = shape[0]
        N = shape[1]
        # Reorganizar para la proyección: de [batch, N, N, num_pair_features] a [batch, num_pair_features, N*N]
        pair_feats = pair_feats.permute(0, 3, 1, 2).reshape(batch, self.pair_bias_proj[0].in_channels, N*N)
        bias = self.pair_bias_proj(pair_feats)  # [batch, num_heads, N*N]
        bias = bias.view(batch, -1, N, N)  # [batch, num_heads, N, N]
        
        for block in self.particle_blocks:
            x_emb = block(x_emb, bias=bias, mask=None)
        
        cls_token = self.cls_token.expand(x_emb.size(0), -1, -1)  # [batch, 1, d_model]
        for block in self.class_blocks:
            cls_token = block(cls_token, x_emb, mask=None)
        
        cls_token = self.norm(cls_token).squeeze(1)  # [batch, d_model]
        logits = self.fc(cls_token)
        return logits

############################################
#   Clase ParticleTransformerClassifier (Wrapper)
############################################

class ParticleTransformerClassifier:
    """
    Wrapper que encapsula el preprocesamiento, entrenamiento e inferencia para jet tagging a nivel de partículas.
    
    **Input esperado (usando Awkward):**
      Se espera que el DataFrame (o similar) tenga las siguientes columnas:
      
      | Columna       | Descripción                                                           | Tipo esperado         |
      |---------------|-----------------------------------------------------------------------|-----------------------|
      | part_px       | Componente x del momentum de cada partícula                           | Awkward Array de float (cada celda: array de longitud variable) |
      | part_py       | Componente y del momentum de cada partícula                           | Awkward Array de float        |
      | part_pz       | Componente z del momentum de cada partícula                           | Awkward Array de float        |
      | part_energy   | Energía de cada partícula                                             | Awkward Array de float        |
      | part_deta     | Diferencia en pseudorapidez (η) entre la partícula y el eje del jet     | Awkward Array de float        |
      | part_dphi     | Diferencia en ángulo (φ) entre la partícula y el eje del jet            | Awkward Array de float        |
      | target        | Etiqueta del jet (por ejemplo, 0 o 1, o entre 0 y num_classes-1)         | Entero                    |
      
      **El preprocesamiento**:
      - Para cada jet se construirá un array de forma [N, 6] (donde N es el número de partículas en ese jet).
      - Se usará `ak.pad_none` para rellenar cada jet a una longitud fija, por ejemplo, 128 (max_num_particles).
      - Se convertirá el resultado a NumPy con `ak.to_numpy` y finalmente a un tensor de PyTorch de forma [num_jets, 128, 6].
    
    **Input final para el modelo:**  
      Tensor de forma [num_jets, max_num_particles, 6] con:
        • Las 6 variables en el siguiente orden:
              1. part_px
              2. part_py
              3. part_pz
              4. part_energy
              5. part_deta
              6. part_dphi
    """
    def __init__(self, input_dim, num_classes, model_params=None, training_params=None, device=device):
        self.input_dim = input_dim  # Ejemplo: 6
        self.num_classes = num_classes
        self.device = device
        
        default_model_params = {
            'd_model': 128,
            'num_heads': 8,
            'num_particle_layers': 8,
            'num_class_layers': 2,
            'd_ff': 512,
            'dropout': 0.1,
            'num_pair_features': 4
        }
        if model_params is not None:
            default_model_params.update(model_params)
        self.model_params = default_model_params
        
        default_training_params = {
            'lr': 1e-4,
            'epochs': 5,
            'batch_size': 128
        }
        if training_params is not None:
            default_training_params.update(training_params)
        self.training_params = default_training_params
        
        self.model = ParticleTransformer(
            input_dim=self.input_dim,
            num_classes=self.num_classes,
            d_model=self.model_params['d_model'],
            num_heads=self.model_params['num_heads'],
            num_particle_layers=self.model_params['num_particle_layers'],
            num_class_layers=self.model_params['num_class_layers'],
            d_ff=self.model_params['d_ff'],
            dropout=self.model_params['dropout'],
            num_pair_features=self.model_params['num_pair_features']
        ).to(self.device)
    
    def preprocess(self, ak_array, max_particles=128):
        """
        Convierte un Awkward Array en un tensor de PyTorch listo para entrenar.
        
        Se espera que ak_array tenga los siguientes campos:
            'part_px', 'part_py', 'part_pz', 'part_energy', 'part_deta', 'part_dphi', 'target'
            
        Para cada jet (cada registro en ak_array) se construye un array de forma [num_particles, 6] 
        (donde num_particles es variable) y se aplica padding a max_particles con None (o 0)
        para obtener una matriz de forma [max_particles, 6].  
        
        Luego, se convierte a NumPy y a tensor.
        """
        fields = ["part_px", "part_py", "part_pz", "part_energy", "part_deta", "part_dphi"]
        
        # Para cada campo, paddear cada lista a max_particles
        padded = {}
        # ak.pad_none: rellena hasta la longitud deseada; clip=True fuerza que las longitudes sean max_particles.
        for field in fields:
            # Cada campo es un Awkward Array con forma [num_jets, variable_length]
            padded[field] = ak.pad_none(ak_array[field], max_particles, clip=True)
            # Convertir a numpy: la forma resultante será [num_jets, max_particles]
            padded[field] = ak.to_numpy(padded[field])
        
        # Stack (concatenar) a lo largo de la última dimensión para obtener [num_jets, max_particles, 6]
        X = np.stack([padded[field] for field in fields], axis=-1)
        # Obtener etiquetas, se asume que 'target' es un campo plano
        # y = ak.to_numpy(ak_array["origin"])
        # Para el target, ahora usamos el campo "origin" (que contiene strings)
        targets_str = ak.to_numpy(ak_array["origin"])
        unique_targets = np.unique(targets_str)
        mapping = {val: i for i, val in enumerate(unique_targets)}
        # Imprimir el mapeo para verificar
        print("Mapping de target:", mapping)
        y = np.array([mapping[val] for val in targets_str], dtype=np.int64)
    
        return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
    
    def create_dataloader(self, X, y, batch_size, shuffle=True):
        dataset = torch.utils.data.TensorDataset(X, y)
        return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    def train(self, ak_array):
        X, y = self.preprocess(ak_array, max_particles=128)
        loader = self.create_dataloader(X, y, self.training_params['batch_size'], shuffle=True)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.training_params['lr'])
        criterion = nn.CrossEntropyLoss()
        self.model.train()
        for epoch in range(self.training_params['epochs']):
            epoch_loss = 0.0
            for batch in loader:
                X_batch, y_batch = [b.to(self.device) for b in batch]
                optimizer.zero_grad()
                outputs = self.model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * X_batch.size(0)
            epoch_loss /= len(loader.dataset)
            print(f"Epoch {epoch+1}/{self.training_params['epochs']}, Loss: {epoch_loss:.4f}")
    
    def evaluate(self, ak_array):
        self.model.eval()
        X, y = self.preprocess(ak_array, max_particles=128)
        loader = self.create_dataloader(X, y, self.training_params['batch_size'], shuffle=False)
        correct, total = 0, 0
        with torch.no_grad():
            for batch in loader:
                X_batch, y_batch = [b.to(self.device) for b in batch]
                outputs = self.model(X_batch)
                _, preds = torch.max(outputs, 1)
                total += y_batch.size(0)
                correct += (preds == y_batch).sum().item()
        print(f"Validation Accuracy: {100 * correct / total:.2f}%")
    
    def predict(self, ak_array):
        self.model.eval()
        X, _ = self.preprocess(ak_array, max_particles=128)
        loader = self.create_dataloader(X, torch.zeros(len(X)), self.training_params['batch_size'], shuffle=False)
        predictions = []
        with torch.no_grad():
            for batch in loader:
                X_batch, _ = [b.to(self.device) for b in batch]
                outputs = self.model(X_batch)
                _, preds = torch.max(outputs, 1)
                predictions.extend(preds.cpu().numpy())
        return predictions

############################################
#           Ejemplo de Uso               #
############################################

if __name__ == "__main__":
    # Lectura de archivos ROOT usando Awkward.
    # Aquí se supone que tienes un archivo ROOT con un árbol llamado "tree;1" y variables definidas en 'variables'.
    # La función read_datasets devolverá un Awkward Array con los datos concatenados de todos los archivos.
    
    from lectura import read_datasets, read_data_yaml  # Asegúrate de tener la función read_data_yaml adecuada.
    
    path = "/Users/tomilee09/Desktop/tesis/data/"
    # Suponemos que data_yaml es un diccionario con las configuraciones, incluyendo la lista de variables.
    data_yaml = read_data_yaml('parametros_parT.yaml')
    
    # Se leen los nombres de datasets y variables
    names_data = [
        data_yaml['HToBB'].values(),
        # data_yaml['HToCC'].values(),
        # data_yaml['HToGG'].values(),
        # data_yaml['HToWW2Q1L'].values(),
        # data_yaml['HToWW4Q'].values(),
        # data_yaml['TTBar'].values(),
        # data_yaml['TTBarLep'].values(),
        # data_yaml['WToQQ'].values(),
        # data_yaml['ZJetsToNuNu'].values(),
        # data_yaml['ZToQQ'].values()
    ]
    variables = data_yaml['variables']  # lista de variables a leer
    
    # Leer los datos: se utilizará Awkward para obtener el array
    ak_all = read_datasets(names_data, variables, data_yaml['scale_variable'], path)
    print("Campos disponibles:", ak.fields(ak_all))  # lista de campos en el Awkward Array
    print("Valores únicos en origin:", np.unique(ak.to_numpy(ak_all["origin"])))
    
    # Crear el clasificador: se espera que cada jet tenga 6 variables por partícula
    input_dim = 6
    num_classes = 2
    classifier = ParticleTransformerClassifier(input_dim, num_classes)
    
    # Entrenar (por ejemplo, usando un subconjunto; aquí se pasa el Awkward Array completo o una muestra)
    # Nota: puedes usar ak.drop_none o ak.random_split para obtener subconjuntos.
    import random
    random.seed(42)
    # Aquí, como ejemplo, usamos todo el array, pero lo ideal es tomar una muestra
    classifier.train(ak_all)
    
    # Evaluar y predecir de forma similar:
    classifier.evaluate(ak_all)
    preds = classifier.predict(ak_all)
    print("Predicciones (primeros 10):", preds[:10])
