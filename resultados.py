# guardar_resultados_local.py
from pathlib import Path
import inspect
import csv

import numpy as np
import awkward as ak
import torch
import uproot

# Si tienes lectura.py en tu repo, lo usamos para parsear tu YAML igual que en el servidor.
# Si no, caemos a PyYAML.
try:
    from lectura import read_data_yaml
    _HAVE_LECTURA = True
except Exception:
    _HAVE_LECTURA = False
    import yaml

from parT import ParticleTransformerClassifier


# -------------------------
# Helpers: YAML
# -------------------------
def _read_yaml(path_yaml: str):
    if _HAVE_LECTURA:
        return read_data_yaml(path_yaml)
    with open(path_yaml, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def _as_file_list(x):
    # En tu analisis.py usas data_yaml["HToBB"].values()
    if isinstance(x, dict):
        return list(x.values())
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, str):
        return [x]
    raise TypeError(f"No sé convertir a lista de archivos: {type(x)}")


# -------------------------
# Helpers: cargar modelo (idéntico espíritu a tu analisis.py)
# -------------------------
def _build_classifier_compatible(num_classes, model_params=None, training_params=None, device=None):
    ctor = ParticleTransformerClassifier.__init__
    params = set(inspect.signature(ctor).parameters.keys()) - {"self"}

    mp = model_params if model_params is not None else {}
    tp = training_params if training_params is not None else {}

    if {"num_classes", "model_params", "training_params", "device"} <= params:
        return ParticleTransformerClassifier(num_classes=num_classes,
                                            model_params=mp,
                                            training_params=tp,
                                            device=device)
    if "num_classes" in params and "device" in params:
        return ParticleTransformerClassifier(num_classes=num_classes, device=device)
    if "num_classes" in params:
        return ParticleTransformerClassifier(num_classes=num_classes)

    for k in ("n_classes", "classes"):
        if k in params and "device" in params:
            return ParticleTransformerClassifier(**{k: num_classes, "device": device})
        if k in params:
            return ParticleTransformerClassifier(**{k: num_classes})

    try:
        return ParticleTransformerClassifier(num_classes)
    except TypeError:
        return ParticleTransformerClassifier()

def _load_classifier(modelo_path: Path, device, fallback_num_classes: int, trusted_checkpoint=True):
    from torch.serialization import add_safe_globals
    add_safe_globals([np.core.multiarray.scalar])
    try:
        from torch.torch_version import TorchVersion
        add_safe_globals([TorchVersion])
    except Exception:
        pass

    try:
        clf = ParticleTransformerClassifier.load(str(modelo_path), device=device)
        print("[OK] Modelo cargado con .load()")
        return clf
    except Exception as e1:
        print("[WARN] Falló .load(), uso torch.load(weights_only=False):", e1)

    if not trusted_checkpoint:
        raise RuntimeError("Fallback con weights_only=False desactivado por seguridad.")

    payload = torch.load(str(modelo_path), map_location=device, weights_only=False)

    init_args       = payload.get("init_args", {}) if isinstance(payload, dict) else {}
    model_params    = payload.get("model_params", None) if isinstance(payload, dict) else None
    training_params = payload.get("training_params", None) if isinstance(payload, dict) else None
    num_classes     = init_args.get("num_classes", fallback_num_classes)

    clf = _build_classifier_compatible(
        num_classes=num_classes,
        model_params=model_params,
        training_params=training_params,
        device=device
    )

    state = None
    if isinstance(payload, dict):
        state = payload.get("model_state", None) or payload.get("state_dict", None)
    if state is None:
        state = payload

    missing, unexpected = clf.model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print("[WARN] load_state_dict missing keys:", missing)
        print("[WARN] load_state_dict unexpected keys:", unexpected)

    if isinstance(payload, dict) and "label_mapping" in payload:
        clf.label_mapping = payload["label_mapping"]

    print("[OK] Modelo reconstruido desde payload.")
    return clf

def _inv_label_mapping(clf):
    lm = getattr(clf, "label_mapping", None)
    if isinstance(lm, dict) and len(lm) > 0:
        return {int(v): str(k) for k, v in lm.items()}
    return None

def _predict_indices(clf, ak_chunk):
    out = clf.predict(ak_chunk)
    if isinstance(out, tuple) and len(out) >= 1:
        y_pred = out[0]
    else:
        y_pred = out
    y_pred = np.asarray(y_pred)

    # Si no es 1D, asumimos scores/probas -> argmax
    if y_pred.ndim != 1:
        y_pred = np.argmax(y_pred, axis=1)

    return y_pred.astype(int)


# -------------------------
# Streaming ROOT -> ak -> pred -> CSV
# -------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Guarda resultados.csv con real,pred (streaming desde ROOT).")
    parser.add_argument("--data-base", default="./data", help="Carpeta local donde están los ROOT.")
    parser.add_argument("--yaml", default="parametros_parT.yaml", help="YAML con variables + samples.")
    parser.add_argument("--artifacts", default="artifacts_2025_10_31_21_54_41", help="Carpeta local de artifacts.")
    parser.add_argument("--model", default="parT_model.pt", help="Nombre del .pt dentro de artifacts.")
    parser.add_argument("--tree", default="Events", help="Nombre del TTree en los ROOT (típico: Events).")
    parser.add_argument("--step", type=int, default=50_000, help="Eventos por chunk (ajusta por RAM).")
    parser.add_argument("--max-events", type=int, default=0, help="0 = sin límite, si no corta para test.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="cpu recomendado en PC normal.")
    parser.add_argument("--out", default="resultados.csv", help="CSV de salida (se guarda junto al script).")
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    print("[INFO] Device:", device)

    data_yaml = _read_yaml(args.yaml)
    variables = list(data_yaml["variables"])
    scale_var = data_yaml.get("scale_variable", None)
    if scale_var and scale_var not in variables:
        variables.append(scale_var)

    # Ojo: incluyo origin yo mismo (no viene de ROOT)
    process_keys = ["HToBB","HToCC","HToGG","HToWW2Q1L","HToWW4Q","TTBar","TTBarLep","WToQQ","ZJetsToNuNu","ZToQQ"]

    artifacts_dir = Path(args.artifacts)
    modelo_path = artifacts_dir / args.model
    if not modelo_path.exists():
        raise FileNotFoundError(f"No encontré el modelo en {modelo_path}")

    clf = _load_classifier(modelo_path, device, fallback_num_classes=len(process_keys))

    inv_map = _inv_label_mapping(clf)  # idx -> label (ideal)
    if inv_map is None:
        # fallback razonable: usa los nombres del YAML en el orden de process_keys
        inv_map = {i: process_keys[i] for i in range(len(process_keys))}

    # Salida junto al script
    out_path = Path(__file__).resolve().parent / args.out
    print("[INFO] Escribiendo:", out_path)

    # Abrimos una vez y vamos append
    with open(out_path, "w", newline="", encoding="utf-8") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["real", "pred"])  # SOLO lo que pediste

        total_written = 0

        for proc in process_keys:
            file_list = _as_file_list(data_yaml[proc])
            file_list = [str(Path(args.data_base) / fn) for fn in file_list]

            print(f"[INFO] Procesando {proc} | n_files={len(file_list)}")

            # uproot.iterate devuelve dict{branch: ak.Array} por chunk
            for arrays in uproot.iterate(
                file_list,
                args.tree,
                variables,
                step_size=args.step,
                library="ak",
                how=dict,
            ):
                # número de eventos del chunk
                some_branch = variables[0]
                n = len(arrays[some_branch])

                # construir ak_chunk con todos los branches + origin
                ak_chunk = ak.Array({k: arrays[k] for k in variables})
                ak_chunk = ak.with_field(ak_chunk, ak.Array(np.repeat(proc, n)), "origin")

                # predicción
                y_pred_idx = _predict_indices(clf, ak_chunk)
                y_pred_lbl = [inv_map.get(int(i), str(int(i))) for i in y_pred_idx]

                # real (string) y pred (string)
                # (real es proc para todos en este chunk)
                w.writerows((proc, p) for p in y_pred_lbl)

                total_written += n
                if total_written % (10 * args.step) < n:
                    print(f"  - escritos {total_written:,}")

                if args.max_events and total_written >= args.max_events:
                    print("[INFO] Cortando por --max-events")
                    break

            if args.max_events and total_written >= args.max_events:
                break

    print(f"[OK] Listo: {out_path} (filas: {total_written:,})")

if __name__ == "__main__":
    main()