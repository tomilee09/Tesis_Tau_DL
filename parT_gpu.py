# -*- coding: utf-8 -*-
import math, sys, os
import numpy as np
import awkward as ak
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ===== Lookahead (opcional) =====
try:
    from torch_optimizer import Lookahead  # pip install torch-optimizer
    _HAVE_LOOKAHEAD = True
except Exception:
    _HAVE_LOOKAHEAD = False

class _LookaheadFallback(torch.optim.Optimizer):
    def __init__(self, optimizer, k=6, alpha=0.5):
        self.optimizer = optimizer
        self.k = k
        self.alpha = alpha
        self.state = {}
        self._step = 0
        self.slow_weights = []
        for group in self.optimizer.param_groups:
            slow_group = []
            for p in group['params']:
                slow_group.append(p.data.clone().detach() if p.requires_grad else None)
            self.slow_weights.append(slow_group)
    def zero_grad(self, set_to_none=False):
        return self.optimizer.zero_grad(set_to_none=set_to_none)
    def step(self, closure=None):
        loss = self.optimizer.step(closure)
        self._step += 1
        if self._step % self.k == 0:
            for gi, group in enumerate(self.optimizer.param_groups):
                for i, p in enumerate(group['params']):
                    if p is None or not p.requires_grad:
                        continue
                    slow = self.slow_weights[gi][i]
                    if slow is None:
                        continue
                    slow.add_(self.alpha * (p.data - slow))
                    p.data.copy_(slow)
        return loss
    @property
    def param_groups(self):
        return self.optimizer.param_groups

# ===== Utilidad memoria =====
def printear_memoria():
    if torch.cuda.is_available():
        mem_act = torch.cuda.memory_allocated() / (1024**3)
        mem_res = torch.cuda.memory_reserved() / (1024**3)
        mem_max = torch.cuda.max_memory_allocated() / (1024**3)
        print(f"[GPU] Allocada: {mem_act:.2f} GB | Reservada: {mem_res:.2f} GB | Pico: {mem_max:.2f} GB")
    else:
        print("[GPU] CUDA no disponible.")

# ======== Físicas: helpers ========
def delta_phi(phi_i, phi_j):
    return (phi_i - phi_j + math.pi) % (2*math.pi) - math.pi

def particle_ftrs(x, eps=1e-8):
    """
    x: [batch, N, 18] con el orden exacto:
    [part_px, part_py, part_pz, part_energy, part_deta, part_dphi,
     part_charge, part_isChargedHadron, part_isNeutralHadron, part_isPhoton,
     part_isElectron, part_isMuon,
     part_d0val, part_d0err, part_dzval, part_dzerr,
     jet_pt, jet_energy]
    Devuelve [batch, N, 17] como en tu pipeline previo.
    """
    px, py, pz, E, deta, dphi = x[...,:6].split(1, dim=-1)
    jet_pt, jet_E = x[...,-2:].split(1, dim=-1)
    d0, d0err, dz, dzerr = x[..., 12:16].split(1, dim=-1)

    pt = torch.sqrt((px.square() + py.square()).clamp(min=eps))
    r_pt = (pt.clamp(min=eps) / jet_pt.clamp(min=eps))
    r_E  = (E.clamp(min=eps)  / jet_E.clamp(min=eps))
    dR = torch.sqrt(deta.square() + dphi.square()).clamp(min=eps)

    lnpt  = torch.log(pt.clamp(min=eps))
    lnE   = torch.log(E.clamp(min=eps))
    ln_rp = torch.log(r_pt.clamp(min=eps))
    ln_rE = torch.log(r_E.clamp(min=eps))

    tanh_d0 = torch.tanh(d0)
    tanh_dz = torch.tanh(dz)

    out = torch.cat([
        lnpt, lnE, ln_rp, ln_rE, dR,         # 5
        x[..., 4:12],                        # deta, dphi, charge, one-hots (6) -> total 11
        tanh_d0, d0err, tanh_dz, dzerr       # 4  -> total 15
    ], dim=-1)                               # + las 2 de antes = 17
    out = torch.nan_to_num(out, nan=0.0)
    return out

def pairwise_ftrs(x4, eps=1e-8):
    """
    x4: [batch, N, 4] = (px, py, pz, E)
    Devuelve [batch, N, N, 4] = (log ΔR, log kT, log z, log m2)
    """
    px, py, pz, E = x4.split(1, dim=-1)
    pt  = torch.sqrt((px.square() + py.square()).clamp(min=eps))
    rap = 0.5 * torch.log((E + pz).clamp(min=eps) / (E - pz).clamp(min=eps))
    phi = torch.atan2(py, px)

    rap_i = rap.unsqueeze(1); rap_j = rap.unsqueeze(2)
    phi_i = phi.unsqueeze(1); phi_j = phi.unsqueeze(2)

    d_rap = rap_j - rap_i
    d_phi = delta_phi(phi_i, phi_j)
    dR = torch.sqrt(d_rap.square() + d_phi.square()).clamp(min=eps)

    pt_i = pt.unsqueeze(1); pt_j = pt.unsqueeze(2)
    kT = torch.minimum(pt_i, pt_j) * dR
    z  = torch.minimum(pt_i, pt_j) / (pt_i + pt_j + 1e-8)
    p_i = x4[...,:3].unsqueeze(1)
    p_j = x4[...,:3].unsqueeze(2)
    E_i = E.unsqueeze(1); E_j = E.unsqueeze(2)
    p_sum = p_j + p_i
    m2 = (E_j + E_i).square() + p_sum.square().sum(dim=-1, keepdim=True)

    feats = [
        torch.log(dR.clamp(min=1e-8)),
        torch.log(kT.clamp(min=1e-8)),
        torch.log(z.clamp(min=1e-8)),
        torch.log(m2.clamp(min=1e-8))
    ]
    out = torch.cat(feats, dim=-1)
    out = torch.nan_to_num(out, nan=0.0)
    return out

# ======== Bloques de red (como tu GPU) ========
class EmbeddingMLP(nn.Module):
    def __init__(self, input_dim, dims):
        super().__init__()
        mods = []
        for dim in dims:
            mods += [nn.LayerNorm(input_dim), nn.Linear(input_dim, dim), nn.GELU()]
            input_dim = dim
        self.embed = nn.Sequential(*mods)
    def forward(self, x): return self.embed(x)

class PairEmbeddingMLP(nn.Module):
    def __init__(self, input_dim, dims):
        super().__init__()
        mods = []
        for dim in dims:
            mods += [nn.Conv1d(input_dim, dim, 1), nn.BatchNorm1d(dim), nn.GELU()]
            input_dim = dim
        self.embed = nn.Sequential(*mods)
    def forward(self, u): return self.embed(u)  # u: [b, C', N*N]

class ParticleMultiheadAttention(nn.Module):
    def __init__(self, input_dim, num_heads, dropout):
        super().__init__()
        assert input_dim % num_heads == 0
        self.num_heads = num_heads
        self.d_k = input_dim // num_heads
        self.Wq = nn.Linear(input_dim, input_dim)
        self.Wk = nn.Linear(input_dim, input_dim)
        self.Wv = nn.Linear(input_dim, input_dim)
        self.Wo = nn.Linear(input_dim, input_dim)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x, u_bias):
        b = x.shape[0]; d = self.num_heads * self.d_k
        Q = self.Wq(x).view(b, -1, self.num_heads, self.d_k).transpose(1,2)
        K = self.Wk(x).view(b, -1, self.num_heads, self.d_k).transpose(1,2)
        V = self.Wv(x).view(b, -1, self.num_heads, self.d_k).transpose(1,2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)  # [b,h,N,N]
        scores = scores + u_bias  # [b,h,N,N]
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        ctx = torch.matmul(attn, V).transpose(1,2).contiguous().view(b, -1, d)
        return self.Wo(ctx)

class FullyConnectedLayers(nn.Module):
    def __init__(self, input_dim, fc_dim, act_dropout):
        super().__init__()
        self.fc = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, fc_dim), nn.GELU(), nn.Dropout(act_dropout),
            nn.LayerNorm(fc_dim),
            nn.Linear(fc_dim, input_dim)
        )
    def forward(self, x): return self.fc(x)

class ParticleAttentionBlock(nn.Module):
    def __init__(self, input_dim, fc_dim, num_heads, dropout=0.1, attn_dropout=0.1, act_dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.num_heads = num_heads
        self.head_dim  = input_dim // num_heads
        self.pre_attn_norm  = nn.LayerNorm(input_dim)
        self.attn           = ParticleMultiheadAttention(input_dim, num_heads, attn_dropout)
        self.post_attn_norm = nn.LayerNorm(input_dim)
        self.c_attn  = nn.Parameter(torch.ones(num_heads), requires_grad=True)
        self.dropout = nn.Dropout(dropout)
        self.fc      = FullyConnectedLayers(input_dim, fc_dim, act_dropout)
        self.w_resid = nn.Parameter(torch.ones(input_dim), requires_grad=True)
    def forward(self, x, u_bias):
        residual = x
        x_norm = self.pre_attn_norm(x)
        attn_out = self.attn(x_norm, u_bias)              # [b,N,d]
        b, N, _ = attn_out.shape
        attn_out = attn_out.view(b, N, self.num_heads, self.head_dim)
        attn_out = torch.einsum('bnhd,h->bndh', attn_out, self.c_attn).reshape(b, N, self.input_dim)
        x = self.post_attn_norm(attn_out)
        x = self.dropout(x)
        x = x + residual
        residual = x
        fc_out = self.fc(x)
        x = self.dropout(fc_out)
        residual = torch.mul(self.w_resid, residual)
        x = x + residual
        return x

class ClassAttentionBlock(nn.Module):
    def __init__(self, input_dim, fc_dim, num_heads, dropout=0.1, attn_dropout=0.1, act_dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.num_heads = num_heads
        self.head_dim  = input_dim // num_heads
        self.pre_attn_norm  = nn.LayerNorm(input_dim)
        self.post_attn_norm = nn.LayerNorm(input_dim)
        self.attn = nn.MultiheadAttention(input_dim, num_heads, dropout=attn_dropout)
        self.c_attn  = nn.Parameter(torch.ones(num_heads), requires_grad=True)
        self.dropout = nn.Dropout(dropout)
        self.fc      = FullyConnectedLayers(input_dim, fc_dim, act_dropout)
        self.w_resid = nn.Parameter(torch.ones(input_dim), requires_grad=True)
    def forward(self, x, class_token):
        residual = class_token
        z = torch.cat((class_token, x), dim=-2)     # [b,1+N,d]
        z = self.pre_attn_norm(z)
        cls_t = class_token.transpose(0,1)          # [1,b,d]
        z_t   = z.transpose(0,1)                    # [1+N,b,d]
        attn_out = self.attn(cls_t, z_t, z_t)[0].transpose(0,1)  # [b,1,d]
        b, N, _ = attn_out.shape
        attn_out = attn_out.view(b, N, self.num_heads, self.head_dim)
        attn_out = torch.einsum('bnhd,h->bndh', attn_out, self.c_attn).reshape(b, N, self.input_dim)
        class_token = self.post_attn_norm(attn_out)
        class_token = self.dropout(class_token)
        class_token = class_token + residual
        residual = class_token
        fc_out = self.fc(class_token)
        x = self.dropout(fc_out)
        residual = torch.mul(self.w_resid, residual)
        class_token = class_token + residual
        return class_token

class ParticleTransformer(nn.Module):
    def __init__(self, num_classes, input_dim, pair_input_dim,
                 embed_dims=[128,512,128], pair_embed_dims=[64,64,64,8],
                 fc_dim=512, final_mlp_dim=256, num_heads=8,
                 dropout=0.1, attn_dropout=0.1,
                 n_part_attn_blocks=8, n_cls_attn_blocks=2):
        super().__init__()
        self.embedding      = EmbeddingMLP(input_dim, embed_dims)
        self.pair_embedding = PairEmbeddingMLP(pair_input_dim, pair_embed_dims)
        d = embed_dims[-1]
        self.part_blocks = nn.ModuleList([
            ParticleAttentionBlock(d, fc_dim, num_heads, dropout, attn_dropout, dropout)
            for _ in range(n_part_attn_blocks)
        ])
        self.cls_blocks = nn.ModuleList([
            ClassAttentionBlock(d, fc_dim, num_heads, dropout, attn_dropout, dropout)
            for _ in range(n_cls_attn_blocks)
        ])
        self.class_token = nn.Parameter(torch.zeros(1,1,d), requires_grad=True)
        nn.init.trunc_normal_(self.class_token, std=.02)
        self.norm = nn.LayerNorm(d)
        self.final_mlp = nn.Sequential(
            nn.Linear(d, final_mlp_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(final_mlp_dim, num_classes)
        )
        self._pair_in_ch = pair_input_dim
        self._pair_out_ch = pair_embed_dims[-1]
        self._num_heads = num_heads

    def forward(self, x):
        # x: [b,N,18] crudas en orden canónico
        u = pairwise_ftrs(x[:, :, :4])                 # [b,N,N,4]
        b, N = u.shape[0], u.shape[1]
        u = u.permute(0,3,1,2).reshape(b, self._pair_in_ch, N*N)  # [b,4,N*N]
        u = self.pair_embedding(u)                     # [b,8,N*N]
        u = u.view(b, self._pair_out_ch, N, N)         # [b,8,N,N] = heads

        x = particle_ftrs(x)                           # [b,N,17]
        x = self.embedding(x)                          # [b,N,d]

        # atención por partículas
        for blk in self.part_blocks:
            x = blk(x, u)

        # class token
        x_cls = self.class_token.expand(x.size(0), -1, -1)
        for blk in self.cls_blocks:
            x_cls = blk(x, x_cls)

        x_cls = self.norm(x_cls).squeeze(1)
        return self.final_mlp(x_cls)

# ======== Dataset/Collate general ========
class JetDataset(Dataset):
    def __init__(self, ak_array, target_mapping):
        self.ak_array = ak_array
        self.target_mapping = target_mapping
    def __len__(self): return len(self.ak_array)
    def __getitem__(self, idx):
        jet = self.ak_array[idx]
        return jet, self.target_mapping[jet["origin"]]

# --- Derivación de one-hots y cargas desde PDG/charge ---
def _carga_por_pdg(pdg):
    a = abs(int(pdg))
    # lepton/electrón/muón
    if a == 11: return -1 if pdg < 0 else 1  # e-=-1, e+=+1
    if a == 13: return -1 if pdg < 0 else 1
    # hadrones comunes
    if a in (211, 321, 2212): return 1 if pdg > 0 else -1  # π±, K±, p/anti-p
    if a in (2112, 130, 310): return 0  # n, K0L, K0S
    # fotón y neutrinos
    if a in (22, 12, 14, 16): return 0
    # default: 0 (desconocido/neutral)
    return 0

def _flags_por_pdg_charge(pdg, charge):
    # booleanos para [isChargedHadron, isNeutralHadron, isPhoton, isElectron, isMuon]
    a = abs(int(pdg))
    isPhoton   = (a == 22)
    isElectron = (a == 11)
    isMuon     = (a == 13)
    # neutrales típicos hadrónicos
    neutral_hadrons = (a in (2112, 130, 310))
    # si no es e/μ/γ y (|charge|>0) => charged hadron (aprox)
    isChargedHadron = (not (isPhoton or isElectron or isMuon)) and (abs(charge) > 0.1) and (not neutral_hadrons)
    isNeutralHadron = (not (isPhoton or isElectron or isMuon)) and ((abs(charge) <= 0.1) or neutral_hadrons)
    return isChargedHadron, isNeutralHadron, isPhoton, isElectron, isMuon

def _get_field(jet, names):
    for n in names:
        if n in ak.fields(jet):
            return jet[n]
    return None

def jet_collate_general(batch, max_particles):
    """
    Devuelve X:[b,N,18], y:[b], robusto a ambos formatos (Future y antiguo).
    """
    import numpy as np
    jets, origins = zip(*batch)
    ak_batch = ak.Array(jets)

    B = len(jets)
    N = max_particles

    # 1) Kinematics por partícula
    def pad_field(name):
        arr = ak.pad_none(ak_batch[name], N, axis=1, clip=True)
        arr = ak.fill_none(arr, 0)
        return ak.to_numpy(arr)

    k_names = ["part_px","part_py","part_pz","part_energy","part_deta","part_dphi"]
    kin = [pad_field(n) if n in ak.fields(ak_batch) else np.zeros((B,N), dtype=float) for n in k_names]

    # 2) Carga por partícula
    if "part_charge" in ak.fields(ak_batch):
        charge = pad_field("part_charge")
    else:
        # derivar desde PDG si no viene
        if "part_pdg" in ak.fields(ak_batch):
            pdg = pad_field("part_pdg")
            fn = np.vectorize(_carga_por_pdg)
            charge = fn(pdg).astype(float)
        else:
            charge = np.zeros((B,N), dtype=float)

    # 3) One-hots por partícula
    have_ids = all(n in ak.fields(ak_batch) for n in
                   ["part_isChargedHadron","part_isNeutralHadron","part_isPhoton","part_isElectron","part_isMuon"])
    if have_ids:
        ids = [pad_field(n) for n in
               ["part_isChargedHadron","part_isNeutralHadron","part_isPhoton","part_isElectron","part_isMuon"]]
    else:
        # derivar desde PDG/charge si no existen
        if "part_pdg" in ak.fields(ak_batch):
            pdg = pad_field("part_pdg").astype(int)
        else:
            pdg = np.zeros((B,N), dtype=int)
        ids = []
        fvec = np.vectorize(lambda pdg, q: _flags_por_pdg_charge(pdg, q))
        # devolvemos 5-tupla; separamos canales
        flags = fvec(pdg, charge)  # tuple of arrays shape (5,B,N)
        for k in range(5):
            ids.append(flags[k].astype(float))

    # 4) Trazas/impact parameters
    # Future: part_dxy, part_dxy_err, part_dz, part_dz_err  -> mapear: d0≈dxy
    def pick_traza(names_fut, names_ant):
        a = _get_field(ak_batch, names_fut)
        if a is None:
            a = _get_field(ak_batch, names_ant)
        if a is None:
            return np.zeros((B,N), dtype=float)
        arr = ak.pad_none(a, N, axis=1, clip=True)
        arr = ak.fill_none(arr, 0)
        return ak.to_numpy(arr)

    d0val = pick_traza(["part_dxy","reco_cand_dxy"], ["part_d0val"])
    d0err = pick_traza(["part_dxy_err","reco_cand_dxy_err"], ["part_d0err"])
    dzval = pick_traza(["part_dz","reco_cand_dz"], ["part_dzval"])
    dzerr = pick_traza(["part_dz_err","reco_cand_dz_err"], ["part_dzerr"])

    # 5) jet-level: pt, energy (broadcast a N)
    def jet_scalar(names, fallback=None):
        v = _get_field(ak_batch, names)
        if v is not None:
            v = np.asarray(ak.to_numpy(v), dtype=float).reshape(B)  # [B]
            return np.repeat(v[:,None], N, axis=1)
        if fallback is not None:
            return fallback
        return np.zeros((B,N), dtype=float)

    # pt/energy directos
    jet_pt = jet_scalar(["jet_pt"])
    jet_energy = jet_scalar(["jet_energy"])

    # — fallback desde reco_jet_p4s —
    if (jet_pt == 0).all() or (jet_energy == 0).all():
        p4 = _get_field(ak_batch, ["reco_jet_p4s"])
        if p4 is not None:
            # soporta [B,1,4] o record con campos
            try:
                # si es record
                fields = ak.fields(p4)
                if fields:
                    def pick(fs, names):
                        for n in names:
                            for f in fs:
                                if f.lower()==n:
                                    return f
                        return None
                    px = p4[pick(fields,["px","x"])]
                    py = p4[pick(fields,["py","y"])]
                    E  = p4[pick(fields,["e","energy","t","tau"])]
                else:
                    px = p4[...,0]; py = p4[...,1]; E = p4[...,3]
                if ak.num(px, axis=-1) == 1:
                    px = px[...,0]; py = py[...,0]; E = E[...,0]
                jp = np.sqrt(ak.to_numpy(px)**2 + ak.to_numpy(py)**2)
                je = ak.to_numpy(E)
                jet_pt = np.repeat(jp[:,None], N, axis=1) if (jet_pt == 0).all() else jet_pt
                jet_energy = np.repeat(je[:,None], N, axis=1) if (jet_energy == 0).all() else jet_energy
            except Exception:
                pass

    # — fallback final: sumar constituyentes (aprox) —
    if (jet_pt == 0).all():
        px_sum = np.sum(kin[0], axis=1)  # suma part_px
        py_sum = np.sum(kin[1], axis=1)
        jp = np.sqrt(px_sum**2 + py_sum**2)
        jet_pt = np.repeat(jp[:,None], N, axis=1)
    if (jet_energy == 0).all():
        je = np.sum(kin[3], axis=1)  # suma part_energy
        jet_energy = np.repeat(je[:,None], N, axis=1)

    # 6) Apilar en el ORDEN canónico (18 canales)
    campos = kin + [charge] + ids + [d0val, d0err, dzval, dzerr] + [jet_pt, jet_energy]
    X = np.stack(campos, axis=-1)
    X = np.nan_to_num(X, nan=0.0).astype(np.float32)
    y = np.array(origins, dtype=np.int64)
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)

# ======== Clasificador con entrenamiento/eval/IO ========
from sklearn.metrics import roc_auc_score
from torch.nn.functional import softmax
try:
    from metrics import background_rejection
    _HAVE_BR = True
except Exception:
    _HAVE_BR = False

class ParticleTransformerClassifier:
    def __init__(self, num_classes=None,
                 model_params=None, training_params=None,
                 device=None, target_mapping=None, seed=1337):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.num_classes = int(num_classes)

        # Seeds básicos
        try:
            torch.manual_seed(seed); np.random.seed(seed)
            if self.device.type == "cuda": torch.cuda.manual_seed_all(seed)
        except Exception:
            pass

        # Config modelo (idéntico a GPU)
        mcfg = dict(
            pair_input_dim=4,
            embed_dims=[128,512,128],
            pair_embed_dims=[64,64,64,8],
            fc_dim=512,
            final_mlp_dim=256,
            num_heads=8,
            dropout=0.1,
            attn_dropout=0.1,
            n_part_attn_blocks=8,
            n_cls_attn_blocks=2,
        )
        if model_params: mcfg.update(model_params)

        # Training cfg por defecto
        if self.device.type == "cuda":
            bs, max_p, nw, use_amp = 128, 128, 2, True
            pin = True
        else:
            bs, max_p, nw, use_amp = 16, 64, 0, False
            pin = False
        tcfg = dict(lr=1e-3, epochs=5, batch=bs, use_amp=use_amp,
                    max_particles=max_p, num_workers=nw, pin_memory=pin,
                    log_every=50)
        if training_params: tcfg.update(training_params)

        self.training_config = tcfg
        self.max_particles   = tcfg["max_particles"]

        self.model = ParticleTransformer(
            num_classes=self.num_classes,
            input_dim=17,                    # después de particle_ftrs
            pair_input_dim=mcfg["pair_input_dim"],
            embed_dims=mcfg["embed_dims"],
            pair_embed_dims=mcfg["pair_embed_dims"],
            fc_dim=mcfg["fc_dim"],
            final_mlp_dim=mcfg["final_mlp_dim"],
            num_heads=mcfg["num_heads"],
            dropout=mcfg["dropout"],
            attn_dropout=mcfg["attn_dropout"],
            n_part_attn_blocks=mcfg["n_part_attn_blocks"],
            n_cls_attn_blocks=mcfg["n_cls_attn_blocks"]
        ).to(self.device)

        self.target_mapping = target_mapping  # se setea al crear loaders
        self.history = {
            "train_loss": [], "val_loss": [],
            "train_acc":  [], "val_acc":  [],
            "batch_logs": []  # NUEVO: lista de dicts {"epoch":e, "batch":i, "loss":x, "lr":lr}
        }

        print(f"[INFO] Clasificador listo (pipeline 18→17, AMP={tcfg['use_amp']}, device={self.device}).")

    def create_dataloader(self, ak_array, batch_size, shuffle=True):
        # construyo mapping si no existe
        if self.target_mapping is None:
            y_all = np.asarray(ak.to_numpy(ak_array["origin"]))
            unicos = np.unique(y_all)
            self.target_mapping = {v:i for i,v in enumerate(unicos)}
        dataset = JetDataset(ak_array, self.target_mapping)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                          pin_memory=self.training_config["pin_memory"],
                          num_workers=self.training_config["num_workers"],
                          persistent_workers=(self.training_config["num_workers"]>0),
                          collate_fn=lambda b: jet_collate_general(b, self.max_particles))

    def train_with_metrics(self, ak_train, ak_val=None):
        loader = self.create_dataloader(ak_train, self.training_config['batch'], shuffle=True)
        val_loader = self.create_dataloader(ak_val, self.training_config['batch'], shuffle=False) if ak_val is not None else None

        inner = torch.optim.RAdam(self.model.parameters(), lr=self.training_config['lr'],
                                  betas=(0.95, 0.999), eps=1e-5)
        optimizer = Lookahead(inner, k=6, alpha=0.5) if _HAVE_LOOKAHEAD else _LookaheadFallback(inner, k=6, alpha=0.5)
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        scaler = torch.amp.GradScaler("cuda", enabled=(self.training_config['use_amp'] and self.device.type=="cuda"))

        total_iters = len(loader) * self.training_config["epochs"]
        decay_start = int(0.7 * total_iters)
        num_decay_iters = max(1, total_iters - decay_start)
        num_decay_steps = 15
        decay_interval = max(1, num_decay_iters // num_decay_steps)
        gamma = 0.01 ** (1. / num_decay_steps)
        def lr_lambda(cur):
            if cur < decay_start: return 1.0
            step = (cur - decay_start) // decay_interval
            return gamma ** step
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        iter_global = 0
        log_every = max(1, int(self.training_config.get("log_every", 50)))

        for ep in range(self.training_config["epochs"]):
            ep_loss, correct, total = 0.0, 0, 0
            for i, (Xb, yb) in enumerate(loader):
                Xb = Xb.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                if self.training_config['use_amp'] and self.device.type=="cuda":
                    with torch.amp.autocast("cuda"):
                        out = self.model(Xb)
                        loss = criterion(out, yb)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer); scaler.update()
                else:
                    out = self.model(Xb)
                    loss = criterion(out, yb)
                    loss.backward(); optimizer.step()
                scheduler.step(); iter_global += 1

                # acumular stats
                ep_loss += loss.item() * Xb.size(0)
                total += Xb.size(0); correct += (out.argmax(1) == yb).sum().item()

                # NUEVO: log por batch
                self.history["batch_logs"].append({
                    "epoch": ep+1, "batch": i+1,
                    "loss": float(loss.item()),
                    "lr": float(scheduler.get_last_lr()[0])
                })
                if (i+1) % log_every == 0:
                    print(f"Epoch {ep+1}/{self.training_config['epochs']} | "
                          f"Batch {i+1}/{len(loader)} | Loss {loss.item():.4f} | "
                          f"LR {scheduler.get_last_lr()[0]:.2e}", flush=True)

            train_loss = ep_loss / max(1,total)
            train_acc  = 100.0 * correct / max(1,total)

            # Validación
            if val_loader is not None:
                self.model.eval()
                v_loss, v_corr, v_tot = 0.0, 0, 0
                all_probs, all_labels = [], []
                with torch.no_grad():
                    for Xv, yv in val_loader:
                        Xv = Xv.to(self.device, non_blocking=True)
                        yv = yv.to(self.device, non_blocking=True)
                        ov = self.model(Xv)
                        v_loss += criterion(ov, yv).item() * Xv.size(0)
                        pv = ov.argmax(1)
                        v_tot += yv.size(0); v_corr += (pv==yv).sum().item()
                        all_probs.append(torch.softmax(ov,1).cpu().numpy())
                        all_labels.append(yv.cpu().numpy())
                val_loss = v_loss / max(1, v_tot)
                val_acc  = 100.0 * v_corr / max(1, v_tot)
                self.model.train()
                print(f"Epoch {ep+1}/{self.training_config['epochs']} | "
                      f"Train Loss {train_loss:.4f} Acc {train_acc:.2f}% | "
                      f"Val Loss {val_loss:.4f} Acc {val_acc:.2f}% | "
                      f"LR {scheduler.get_last_lr()[0]:.2e}", flush=True)
                # AUC/BR (opcional)
                try:
                    probs = np.concatenate(all_probs, axis=0)
                    labels = np.concatenate(all_labels, axis=0)
                    auc = roc_auc_score(labels, probs, average="macro", multi_class="ovo")
                    print(f"[VAL] AUC macro-ovo: {100*auc:.2f}%")
                    if _HAVE_BR:
                        background_rejection(self.target_mapping, probs, labels)
                except Exception as e:
                    print(f"[WARN] AUC/BR no disponible: {e}")
            else:
                print(f"Epoch {ep+1}/{self.training_config['epochs']} | "
                      f"Train Loss {train_loss:.4f} Acc {train_acc:.2f}% | "
                      f"LR {scheduler.get_last_lr()[0]:.2e}", flush=True)

            # Guardar historia por época
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss if val_loader is not None else float("nan"))
            self.history["val_acc"].append(val_acc if val_loader is not None else float("nan"))

    # API para test/predicción
    def _make_eval_loader(self, ak_array):
        return self.create_dataloader(ak_array, self.training_config['batch'], shuffle=False)

    def evaluate(self, ak_array):
        self.model.eval()
        loader = self._make_eval_loader(ak_array)
        correct, total = 0, 0
        with torch.no_grad():
            for Xb, yb in loader:
                Xb = Xb.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True)
                out = self.model(Xb)
                pred = out.argmax(1)
                total += yb.size(0); correct += (pred==yb).sum().item()
        print(f"Validation Accuracy: {100.0*correct/max(1,total):.2f}%")

    def _predicciones(self, ak_array, devolver_probas=False):
        self.model.eval()
        loader = self._make_eval_loader(ak_array)
        y_true, y_pred, y_prob = [], [], []
        with torch.no_grad():
            for Xb, yb in loader:
                Xb = Xb.to(self.device, non_blocking=True)
                out = self.model(Xb)
                pr = out.argmax(1).cpu().numpy()
                y_pred.append(pr); y_true.append(yb.numpy())
                if devolver_probas:
                    y_prob.append(torch.softmax(out,1).cpu().numpy())
        y_true = np.concatenate(y_true, axis=0)
        y_pred = np.concatenate(y_pred, axis=0)
        if devolver_probas:
            y_prob = np.concatenate(y_prob, axis=0)
            return y_true, y_pred, y_prob
        return y_true, y_pred

    def predict(self, ak_array):
        _, y_pred = self._predicciones(ak_array, devolver_probas=False)
        return y_pred

    def save(self, path):
        payload = dict(
            model_state=self.model.state_dict(),
            model_params={}, training_params=self.training_config,
            init_args=dict(input_dim=17, num_classes=self.num_classes),
            versions=dict(torch=torch.__version__, numpy=np.__version__,
                          awkward=ak.__version__, python=sys.version),
            target_mapping=self.target_mapping,
            history=self.history
        )
        torch.save(payload, path)
        print(f"Modelo guardado en: {path}")

    @classmethod
    def load(cls, path, device=None, **kwargs):
        ckpt = torch.load(path, map_location=(device or ("cuda" if torch.cuda.is_available() else "cpu")))
        obj = cls(num_classes=ckpt["init_args"]["num_classes"],
                  model_params=ckpt.get("model_params", {}),
                  training_params=ckpt.get("training_params", {}),
                  device=device, target_mapping=ckpt.get("target_mapping", None))
        obj.model.load_state_dict(ckpt["model_state"])
        obj.history = ckpt.get("history", {"train_loss":[], "val_loss":[], "train_acc":[], "val_acc":[], "batch_logs":[]})
        print(f"Modelo cargado desde: {path}")
        return obj

    # Utilidades para exportar historia
    def exportar_historia_csv(self, ruta_csv):
        import csv
        with open(ruta_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch","train_loss","val_loss","train_acc","val_acc"])
            m = max(len(self.history["train_loss"]), len(self.history["val_loss"]))
            for i in range(m):
                w.writerow([
                    i+1,
                    self.history["train_loss"][i] if i < len(self.history["train_loss"]) else "",
                    self.history["val_loss"][i]   if i < len(self.history["val_loss"])   else "",
                    self.history["train_acc"][i]  if i < len(self.history["train_acc"])  else "",
                    self.history["val_acc"][i]    if i < len(self.history["val_acc"])    else "",
                ])
        print(f"[OK] Historia por época exportada a {ruta_csv}")

    def exportar_batches_csv(self, ruta_csv):
        import csv
        with open(ruta_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["epoch","batch","loss","lr"])
            w.writeheader()
            for row in self.history.get("batch_logs", []):
                w.writerow(row)
        print(f"[OK] Historia por batch exportada a {ruta_csv}")