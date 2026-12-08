"""
pluma_utils.py - funções compartilhadas do projeto de detecção e análise de pluma.

Copie este arquivo para a pasta do projeto no Drive (PASTA_PROJETO) e, em cada notebook:
    import sys; sys.path.insert(0, PASTA_PROJETO)
    import pluma_utils as pu

Convenções (valem para todo o projeto):
  * coordenadas de imagem: x para a direita, y para BAIXO, em pixels;
  * orientação da pluma: ângulo do eixo principal em relação a +x, em graus, no intervalo [0, 180);
    0° = horizontal, 90° = vertical (como y cresce para baixo, ângulos crescem no sentido horário);
  * vento: u = componente leste (m/s), v = componente norte (m/s), como no ERA5;
  * azimute da câmera: direção COMPASS (0° = norte, 90° = leste) para onde a câmera aponta;
  * horários: sempre UTC nas tabelas de análise.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# Reprodutibilidade e metadados
# ----------------------------------------------------------------------------
def sha256_arquivo(caminho, bloco=1 << 20):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for parte in iter(lambda: f.read(bloco), b""):
            h.update(parte)
    return h.hexdigest()


def registrar(pasta_registro, nome, **info):
    """Acrescenta uma linha JSON ao registro de experimentos (registro.jsonl)."""
    pasta = Path(pasta_registro)
    pasta.mkdir(parents=True, exist_ok=True)
    linha = {"nome": nome, "quando_utc": datetime.now(timezone.utc).isoformat(), **info}
    with open(pasta / "registro.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(linha, ensure_ascii=False, default=str) + "\n")
    return linha


def para_utc(data_hora_local, fuso="America/Sao_Paulo"):
    """Converte um horário local (str/Timestamp, sem fuso) para um Timestamp em UTC."""
    from zoneinfo import ZoneInfo

    t = pd.Timestamp(data_hora_local)
    if t.tzinfo is None:
        t = t.tz_localize(ZoneInfo(fuso))
    return t.tz_convert("UTC")


# ----------------------------------------------------------------------------
# Divisão treino / validação / teste
# ----------------------------------------------------------------------------
def dividir_por_grupo(grupos, frac=(0.7, 0.15, 0.15), seed=42):
    """
    Divide GRUPOS inteiros (sequência, local ou data) entre treino/val/teste.
    `grupos` é uma lista de identificadores (um por quadro ou um por grupo).
    Retorna dict {grupo: 'treino'|'val'|'teste'}. Nenhum grupo é repartido.
    """
    unicos = sorted(set(grupos))
    rng = np.random.default_rng(seed)
    rng.shuffle(unicos)
    n = len(unicos)
    if n < 3:
        raise ValueError(
            f"Só há {n} grupo(s); não dá para separar por grupo. "
            "Use dividir_temporal (um único vídeo) ou adicione outras sequências."
        )
    n_val = max(1, round(n * frac[1]))
    n_teste = max(1, round(n * frac[2]))
    n_treino = n - n_val - n_teste
    if n_treino < 1:
        raise ValueError("Grupos insuficientes para a proporção pedida.")
    rotulos = ["treino"] * n_treino + ["val"] * n_val + ["teste"] * n_teste
    return dict(zip(unicos, rotulos))


def dividir_temporal(n_quadros, frac=(0.7, 0.15, 0.15), folga=15):
    """
    Para UM vídeo: blocos contíguos treino -> val -> teste, com `folga` quadros
    descartados entre blocos (quadros vizinhos são quase idênticos).
    Retorna array de rótulos ('treino', 'val', 'teste', 'descartado').
    """
    r = np.array(["descartado"] * n_quadros, dtype=object)
    i1 = int(n_quadros * frac[0])
    i2 = int(n_quadros * (frac[0] + frac[1]))
    r[: max(i1 - folga, 0)] = "treino"
    r[i1 : max(i2 - folga, i1)] = "val"
    r[i2:] = "teste"
    return r


# ----------------------------------------------------------------------------
# Atributos da máscara
# ----------------------------------------------------------------------------
def atributos_mascara(mask):
    """
    Atributos APARENTES (em pixels) de uma máscara binária (H x W).
    Retorna dict, ou None se a máscara estiver vazia.
    """
    m = np.asarray(mask).astype(bool)
    altura_img, largura_img = m.shape
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        return None
    area = int(xs.size)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    larg, alt = x1 - x0 + 1, y1 - y0 + 1
    cx, cy = float(xs.mean()), float(ys.mean())

    orient, comp_eixo, larg_eixo = np.nan, np.nan, np.nan
    if area > 2:
        cov = np.cov(np.vstack([xs, ys]))
        valores, vetores = np.linalg.eigh(cov)  # crescente
        v = vetores[:, 1]  # eixo de maior variância
        orient = float(np.degrees(np.arctan2(v[1], v[0])) % 180)
        # eixos totais de uma elipse com a mesma covariância: 4*sqrt(autovalor)
        comp_eixo = float(4 * np.sqrt(valores[1]))
        larg_eixo = float(4 * np.sqrt(max(valores[0], 0)))

    return {
        "area_px": area,
        "frac_imagem": area / (altura_img * largura_img),
        "x0": x0, "y0": y0, "x1": x1, "y1": y1,
        "largura_px": larg, "altura_px": alt,
        "razao_larg_alt": larg / alt,
        "cx": cx, "cy": cy,
        "orientacao_graus": orient,
        "comp_eixo_px": comp_eixo, "larg_eixo_px": larg_eixo,
    }


def iou_mascaras(a, b):
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    uniao = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / uniao) if uniao else np.nan


def iou_caixas(a, b):
    """Caixas [x0, y0, x1, y1]."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(ix1 - ix0, 0) * max(iy1 - iy0, 0)
    area_a = max(a[2] - a[0], 0) * max(a[3] - a[1], 0)
    area_b = max(b[2] - b[0], 0) * max(b[3] - b[1], 0)
    uniao = area_a + area_b - inter
    return float(inter / uniao) if uniao > 0 else 0.0


# ----------------------------------------------------------------------------
# Associação temporal e deslocamento aparente
# ----------------------------------------------------------------------------
def associar_deteccoes(det, iou_min=0.05, dist_max_px=150.0, max_lacuna_s=1.0):
    """
    Associa detecções entre quadros. `det` precisa de: t_s, x0, y0, x1, y1, cx, cy.
    Guloso por custo = (1 - IoU) + 0.1 * distância/dist_max. Uma detecção é candidata
    a uma trilha se IoU >= iou_min OU distância de centroides <= dist_max_px.
    Trilhas sem observação por mais de `max_lacuna_s` são encerradas.
    Retorna cópia com a coluna track_id.
    """
    det = det.sort_values("t_s").reset_index(drop=True).copy()
    det["track_id"] = -1
    ativos, proximo = {}, 0
    for t, grupo in det.groupby("t_s", sort=True):
        ativos = {k: v for k, v in ativos.items() if t - v["t_s"] <= max_lacuna_s}
        pares = []
        for i, r in grupo.iterrows():
            caixa_r = [r.x0, r.y0, r.x1, r.y1]
            for k, v in ativos.items():
                iou = iou_caixas(caixa_r, v["caixa"])
                d = float(np.hypot(r.cx - v["cx"], r.cy - v["cy"]))
                if iou >= iou_min or d <= dist_max_px:
                    pares.append(((1 - iou) + 0.1 * d / dist_max_px, i, k))
        usados_i, usados_k = set(), set()
        for _, i, k in sorted(pares):
            if i in usados_i or k in usados_k:
                continue
            det.loc[i, "track_id"] = k
            usados_i.add(i); usados_k.add(k)
        for i, r in grupo.iterrows():
            if i not in usados_i:
                det.loc[i, "track_id"] = proximo
                proximo += 1
            k = int(det.loc[i, "track_id"])
            ativos[k] = {"t_s": t, "cx": r.cx, "cy": r.cy, "caixa": [r.x0, r.y0, r.x1, r.y1]}
    return det


def deslocamento_aparente(det, max_lacuna_s=1.0):
    """
    Δc_t = c_{t+1} - c_t por trilha, em pixels (e px/s). Onde o intervalo entre
    observações excede `max_lacuna_s` o deslocamento fica NaN e `lacuna=True`
    (não se interpola trajetória em trechos sem observação).
    O deslocamento fica associado ao instante t+1 (o quadro atual da linha).
    """
    partes = []
    for _, g in det.sort_values("t_s").groupby("track_id"):
        g = g.copy()
        g["dt_s"] = g["t_s"].diff()
        g["du_px"] = g["cx"].diff()
        g["dv_px"] = g["cy"].diff()
        g["lacuna"] = g["dt_s"] > max_lacuna_s
        invalido = g["lacuna"] | g["dt_s"].isna()
        g.loc[invalido, ["du_px", "dv_px"]] = np.nan
        g["vu_px_s"] = g["du_px"] / g["dt_s"]
        g["vv_px_s"] = g["dv_px"] / g["dt_s"]
        partes.append(g)
    return pd.concat(partes).sort_values("t_s").reset_index(drop=True)


# ----------------------------------------------------------------------------
# Vento: convenções e projeção no plano da imagem
# ----------------------------------------------------------------------------
def velocidade(u, v):
    return np.hypot(u, v)


def direcao_met_de_onde_vem(u, v):
    """Convenção meteorológica: ângulo (0° = norte, horário) DE ONDE o vento vem."""
    return (270.0 - np.degrees(np.arctan2(v, u))) % 360.0


def direcao_para_onde_vai(u, v):
    """Ângulo compass (0° = norte, horário) PARA ONDE o vento sopra (= onde a pluma é levada)."""
    return (90.0 - np.degrees(np.arctan2(v, u))) % 360.0


def vento_no_plano_imagem(u, v, azimute_camera_graus):
    """
    Decompõe o vento horizontal em relação à câmera.
    Retorna (u_direita, w_profundidade) em m/s:
      u_direita     > 0: vento sopra para a DIREITA da imagem (visível como Δu > 0);
      w_profundidade > 0: vento sopra para LONGE da câmera (quase invisível em 2D).
    Dedução: com a câmera apontando para o azimute θ, a direita da imagem é o azimute θ+90°,
    cujo vetor (leste, norte) é (cos θ, -sin θ); a profundidade é (sin θ, cos θ).
    """
    th = np.radians(azimute_camera_graus)
    return u * np.cos(th) - v * np.sin(th), u * np.sin(th) + v * np.cos(th)
