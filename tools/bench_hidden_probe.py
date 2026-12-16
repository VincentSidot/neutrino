#!/usr/bin/env python3
"""Large-scale validation of Qwen4 `result_norm` (f32[2048]) linear probe for `thinking=auto` (#115).

Builds a balanced EN+FR+Code dataset from HuggingFace public datasets + deconfounded
FR/EN hard-negatives, extracts step-0 `result_norm` vectors from `neutrino-serve`,
and evaluates:
  1. 5-fold stratified CV on N~1,380 public+deconfounded prompts (vs Length-only & Lexical).
  2. Zero-shot OOD transfer: train ONLY on public+deconfounded -> test on 242 unseen real `tau` turns.
  3. Combined 5-fold CV + confidence-gated `P(off) > tau` safety curve (driving `high->off < 2%`).
  4. Learning curve across N = 200..1,600.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

TAU_TOOLS = "/home/vsidot/dev/perso/zig/tau/tools"
if os.path.isdir(TAU_TOOLS):
    sys.path.insert(0, TAU_TOOLS)
import bench_thinking_router as btr  # type: ignore  # noqa: E402

NEUTRINO_BIN = "/home/vsidot/dev/perso/zig/neutrino/zig-out/bin/neutrino-serve"
DEFAULT_CONFIG = os.path.expanduser("~/.config/neutrino/voice.zon")
CACHE_DIR = Path(os.path.expanduser("~/.cache/neutrino"))
DATASET_PATH = CACHE_DIR / "thinking_probe_dataset.jsonl"
ACTS_PATH = CACHE_DIR / "thinking_probe_activations.npz"

LABEL_TO_ID = {"off": 0, "low": 1, "high": 2}
ID_TO_LABEL = {0: "off", 1: "low", 2: "high"}


def hf_fetch_rows(dataset: str, offset: int, length: int = 100) -> List[Dict[str, Any]]:
    url = (
        f"https://datasets-server.huggingface.co/rows?"
        f"dataset={dataset}&config=default&split=train&offset={offset}&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "neutrino-probe-bench/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read().decode("utf-8"))
    return [row["row"] for row in data.get("rows", [])]


def build_deconfounded_fr_en() -> List[Dict[str, Any]]:
    """Deconfounded FR+EN prompts: short-hard (`high`) & long-easy (`off`) to defeat length shortcuts."""
    short_hard = [
        "Pourquoi ce mutex deadlock ?",
        "Prouve que racine de 2 est irrationnel.",
        "Debug cette race condition sur mon ring buffer.",
        "Comment optimiser un GEMM INT8 sur sm_86 ?",
        "Why does this lock-free queue ABA-fail?",
        "Prove the halting problem is undecidable.",
        "Quelle complexité amortie pour un Union-Find ?",
        "Trouve la fuite mémoire dans ce defer Zig.",
        "How do I avoid bank conflicts in 32x32 SMEM transpose?",
        "Pourquoi mon KV cache diverge après compaction ?",
        "Compare B-tree vs LSM-tree pour un WAL NVMe.",
        "Explique le paradoxe de Banach-Tarski rigoureusement.",
        "Fix this off-by-one bug in binary search.",
        "Comment synchroniser deux streams CUDA sans host stall ?",
        "Concevoir un scheduler continuous batching sans famine.",
        "Calcule l'intégrale de exp(-x^2) sur R.",
        "Pourquoi mon softmax NaN en FP16 ?",
        "Refactor this parser to be zero-allocation.",
        "Analyse l'impact PCIe Gen3 sur l'offload MoE.",
        "How does RoPE extrapolate to 1M context?",
        "Trouve un contre-exemple à cette conjecture.",
        "Écris un allocateur arena thread-safe en Zig.",
        "Why does my TCP server leak file descriptors on RST?",
        "Optimise cette requête SQL qui fait un full table scan.",
        "Explique la différence entre acquire/release et seq_cst.",
        "Quelle stratégie de quantization pour garder KL < 1e-3 ?",
        "Debug pourquoi ptxas spill 32 bytes sur ce kernel.",
        "Implement Dijkstra with a binary heap in 30 lines.",
        "Comment garantir l'atomicité d'un write + rename sur ext4 ?",
        "Pourquoi le décodeur spéculatif baisse en acceptance rate ?",
    ]
    long_easy = [
        "Salut ! Merci beaucoup pour tout le boulot que tu as fait ce matin, franchement c'est super propre et ça marche nickel, bonne continuation !",
        "Hey there, thanks a ton for helping me out earlier today, everything looks really clean and ready to go, appreciate it!",
        "Oki parfait, c'est exactement ce que je voulais entendre, tu peux laisser comme ça pour l'instant, merci encore !",
        "Bonjour ! J'espère que tu passes une excellente journée, je voulais juste te dire coucou et vérifier que tout est bien en ligne.",
        "Super top nickel, j'adore le résultat, rien à redire du tout, on verra la suite un peu plus tard dans la journée.",
        "Awesome, thank you so much for the quick update, that completely answers my question and everything looks great on my side!",
        "D'accord entendu, pas de souci du tout, on reprendra ça demain matin tranquillement quand je serai devant mon bureau.",
        "Oui oui c'est tout bon pour moi, tu as géré comme un chef, bonne soirée et à très vite !",
        "Hello! Just checking in to say hi and thank you again for the clean summary, no further action needed right now.",
        "Merci infiniment, c'est clair, net et précis, exactement le niveau de détail que j'attendais, parfait !",
        "Ok cool",
        "Merci !",
        "Salut, ça va ?",
        "Parfait, top !",
        "Oui vas-y",
        "Non laisse tomber merci",
        "Hello!",
        "Thanks a lot!",
        "Sounds good to me!",
        "Got it, cheers!",
        "Quelle heure est-il à Paris ?",
        "C'est quoi la capitale de l'Australie ?",
        "Combien font 8 fois 7 ?",
        "Dis-moi une blague courte.",
        "Traduis 'good morning' en espagnol.",
        "What is the capital of Japan?",
        "How many days are in a leap year?",
        "Give me a quick synonym for 'fast'.",
        "Bonjour, tu peux me souhaiter bonne chance ?",
        "Nickel, merci beaucoup !",
    ]
    medium_fr_en = [
        "Résume en 3 points les différences entre HTTP/1.1 et HTTP/2.",
        "Donne-moi la commande git pour annuler le dernier commit sans perdre mes modifs.",
        "Explique brièvement ce que fait un index B-tree en base de données.",
        "Écris un court email pro pour décaler une réunion à jeudi 14h.",
        "Quels sont les raccourcis principaux dans tmux ?",
        "Convertis cette liste de noms en JSON propre : Alice, Bob, Charlie.",
        "Quelle est la différence entre TCP et UDP en une phrase ?",
        "Comment lister les processus qui utilisent le port 8080 sous Linux ?",
        "Summarize the pros and cons of SQLite vs Postgres for a single-user CLI.",
        "Write a bash one-liner to find the 10 largest files in the current directory.",
        "Explain what CORS headers do in 3 bullet points.",
        "Give me 5 clean name ideas for a minimalist local AI assistant.",
        "Comment vérifier l'espace disque disponible en Go sur Linux ?",
        "Traduis ce paragraphe technique en anglais fluide : Le serveur expose une API SSE.",
        "What does `git rebase --onto` do in simple terms?",
        "Donne-moi un exemple de fichier systemd user unit minimal.",
        "Comment filtrer un JSON avec jq pour extraire le champ id ?",
        "Explain the difference between `const` and `var` in Zig.",
        "Liste les avantages principaux du format Parquet par rapport au CSV.",
        "Comment compresser un dossier en tar.zst sous Linux ?",
        "Rewrite this sentence to sound more concise: In order to make sure we do not miss anything.",
        "Quelle commande curl permet d'envoyer un JSON en POST ?",
        "Explain what an ArenaAllocator is useful for in 2 sentences.",
        "Comment voir la température et la VRAM GPU avec nvidia-smi ?",
        "Give a quick checklist before opening a pull request.",
        "C'est quoi la différence entre SSE et WebSocket ?",
        "Comment tuer un processus par nom sur Linux ?",
        "Write a short docstring for a function that parses ISO-8601 dates.",
        "Quelles sont les bonnes pratiques pour nommer des branches git ?",
        "Explain what a bloom filter does in plain English.",
    ]
    out: List[Dict[str, Any]] = []
    for p in short_hard:
        out.append({"prompt": p, "label": "high", "source": "deconfounded_fr_en"})
    for p in long_easy:
        out.append({"prompt": p, "label": "off", "source": "deconfounded_fr_en"})
    for p in medium_fr_en:
        out.append({"prompt": p, "label": "low", "source": "deconfounded_fr_en"})
    return out


def build_public_dataset(rebuild: bool = False) -> List[Dict[str, Any]]:
    if DATASET_PATH.exists() and not rebuild:
        rows = [json.loads(line) for line in DATASET_PATH.read_text().splitlines() if line.strip()]
        if len(rows) >= 1000:
            return rows

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    seen = set()

    def add(prompt: str, label: str, source: str) -> None:
        p = (prompt or "").strip()
        if not p or len(p) > 2000 or p in seen:
            return
        seen.add(p)
        rows.append({"prompt": p, "label": label, "source": source})

    # 1. AmirMohseni/reasoning-router-data-v2 (Apache-2.0, Qwen3 hybrid think/no_think)
    print("Fetching AmirMohseni/reasoning-router-data-v2...", flush=True)
    rr_think, rr_no = [], []
    for off in range(0, 1200, 100):
        for r in hf_fetch_rows("AmirMohseni/reasoning-router-data-v2", off, 100):
            lbl = str(r.get("label", "")).strip().lower()
            p = str(r.get("prompt", "")).strip()
            if not p or len(p) > 1500:
                continue
            if lbl == "think" and len(rr_think) < 250:
                rr_think.append(p)
            elif lbl == "no_think" and len(rr_no) < 250:
                rr_no.append(p)
        if len(rr_think) >= 250 and len(rr_no) >= 250:
            break
    for p in rr_think:
        add(p, "high", "reasoning_router_v2")
    for p in rr_no:
        add(p, "off" if len(p) < 90 else "low", "reasoning_router_v2")

    # 2. agentlans/prompt-difficulty (CC-BY-4.0, continuous difficulty -> 3 clean quantiles)
    print("Fetching agentlans/prompt-difficulty...", flush=True)
    pd_raw = []
    for off in range(0, 900, 100):
        for r in hf_fetch_rows("agentlans/prompt-difficulty", off, 100):
            p = str(r.get("prompt", "")).strip()
            d = r.get("transformed_difficulty")
            if p and len(p) <= 1500 and isinstance(d, (int, float)):
                pd_raw.append((float(d), p))
    pd_raw.sort(key=lambda x: x[0])
    n_pd = len(pd_raw)
    if n_pd >= 300:
        for _, p in pd_raw[:180]:
            add(p, "off", "prompt_difficulty")
        mid0 = n_pd // 2 - 90
        for _, p in pd_raw[mid0 : mid0 + 180]:
            add(p, "low", "prompt_difficulty")
        for _, p in pd_raw[-180:]:
            add(p, "high", "prompt_difficulty")

    # 3. agentlans/alpaca-prompts-annotated (NVIDIA task_type + complexity score)
    print("Fetching agentlans/alpaca-prompts-annotated...", flush=True)
    al_raw = []
    for off in range(0, 800, 100):
        for r in hf_fetch_rows("agentlans/alpaca-prompts-annotated", off, 100):
            p = str(r.get("prompt", "")).strip()
            c = r.get("prompt_complexity_score")
            reas = r.get("reasoning")
            if p and len(p) <= 1500 and isinstance(c, (int, float)):
                al_raw.append((float(c), float(reas or 0.0), p))
    al_raw.sort(key=lambda x: x[0])
    n_al = len(al_raw)
    if n_al >= 300:
        for _, _, p in al_raw[:120]:
            add(p, "off", "alpaca_annotated")
        mid0 = n_al // 2 - 60
        for _, _, p in al_raw[mid0 : mid0 + 120]:
            add(p, "low", "alpaca_annotated")
        for _, _, p in al_raw[-120:]:
            add(p, "high", "alpaca_annotated")

    # 4. Deconfounded FR+EN+Code prompts
    for item in build_deconfounded_fr_en():
        add(item["prompt"], item["label"], item["source"])

    rng = random.Random(42)
    rng.shuffle(rows)
    DATASET_PATH.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    return rows


def extract_activations(
    all_rows: List[Dict[str, Any]],
    port: int,
    config_path: str,
    rebuild: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if ACTS_PATH.exists() and not rebuild:
        z = np.load(ACTS_PATH, allow_pickle=False)
        if z["X"].shape[0] == len(all_rows):
            return z["X"].astype(np.float64), z["y"], z["lex"], z["is_real"], z["lengths"]

    url = f"http://127.0.0.1:{port}"
    log_f = open("/tmp/neutrino-probe-scale.log", "w")
    proc = subprocess.Popen(
        [NEUTRINO_BIN, "--config", config_path, "--port", str(port)],
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    try:
        t0 = time.time()
        while time.time() - t0 < 90:
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("neutrino-serve did not start; see /tmp/neutrino-probe-scale.log")

        X_list = []
        y_list = []
        lex_list = []
        real_list = []
        len_list = []
        t_start = time.time()
        for idx, row in enumerate(all_rows):
            req = urllib.request.Request(
                f"{url}/v1/chat/completions",
                data=json.dumps({
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": row["prompt"]}],
                    "reasoning_effort": "off",
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "include_hidden_state": True,
                    "cache_policy": "ephemeral",
                }).encode(),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                resp = json.loads(r.read().decode())
            hs = resp.get("usage", {}).get("hidden_state")
            if not hs:
                raise RuntimeError(f"missing hidden_state at row {idx}")
            X_list.append(hs)
            y_list.append(LABEL_TO_ID[row["label"]])
            lex_list.append(LABEL_TO_ID[btr.predict_heuristic(row["prompt"])])
            real_list.append(1 if row["source"] == "tau_real" else 0)
            len_list.append(len(row["prompt"]))
            if (idx + 1) % 200 == 0 or (idx + 1) == len(all_rows):
                dt = time.time() - t_start
                print(f"  extracted {idx+1}/{len(all_rows)} ({dt:.1f}s, {dt/(idx+1)*1000:.1f} ms/prompt)", flush=True)

        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.int32)
        lex = np.array(lex_list, dtype=np.int32)
        is_real = np.array(real_list, dtype=np.int32)
        lengths = np.array(len_list, dtype=np.int32)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ACTS_PATH, X=X, y=y, lex=lex, is_real=is_real, lengths=lengths)
        return X.astype(np.float64), y, lex, is_real, lengths
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def fit_l2_logreg(
    X: np.ndarray,
    y: np.ndarray,
    reg: float = 20.0,
    lr: float = 0.2,
    steps: int = 500,
    class_weight: Dict[int, float] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    n, d = X.shape
    W = np.zeros((d, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    Y = np.eye(3, dtype=np.float64)[y]
    sw = np.ones((n, 1), dtype=np.float64) if class_weight is None else np.array([class_weight[int(c)] for c in y])[:, None]
    sw_sum = float(np.sum(sw))
    for _ in range(steps):
        P = softmax(X @ W + b)
        diff = (P - Y) * sw / sw_sum
        W -= lr * (X.T @ diff + (reg / n) * W)
        b -= lr * np.sum(diff, axis=0)
    return W, b


def predict_with_gate(probs: np.ndarray, off_thresh: float = 0.0) -> np.ndarray:
    preds = np.argmax(probs, axis=1)
    if off_thresh > 0.0:
        # Conservative safety gate: only emit `off` when P(off) >= off_thresh, else promote to `low`.
        demote = (preds == 0) & (probs[:, 0] < off_thresh)
        preds = np.where(demote, 1, preds)
    return preds


def metrics_of(y: np.ndarray, preds: np.ndarray) -> Tuple[float, float, float, float]:
    acc = float(np.mean(preds == y))
    over = float(np.mean(preds > y))
    under = float(np.mean(preds < y))
    hi = y == 2
    hi_off = float(np.mean(preds[hi] == 0)) if np.any(hi) else 0.0
    return acc, over, under, hi_off


def cv_probs(X: np.ndarray, y: np.ndarray, reg: float, class_weight=None, k: int = 5) -> np.ndarray:
    rng = np.random.default_rng(42)
    folds: List[List[int]] = [[] for _ in range(k)]
    for c in range(3):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for i, ix in enumerate(idx):
            folds[i % k].append(int(ix))
    out_probs = np.zeros((len(y), 3), dtype=np.float64)
    for fi in range(k):
        va = np.array(folds[fi], dtype=int)
        tr = np.concatenate([np.array(folds[j], dtype=int) for j in range(k) if j != fi])
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = X[tr].std(axis=0, keepdims=True) + 1e-6
        W, b = fit_l2_logreg((X[tr] - mu) / sd, y[tr], reg=reg, class_weight=class_weight)
        out_probs[va] = softmax(((X[va] - mu) / sd) @ W + b)
    return out_probs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-dataset", action="store_true")
    ap.add_argument("--rebuild-acts", action="store_true")
    ap.add_argument("--port", type=int, default=8095)
    args = ap.parse_args()

    pub_rows = build_public_dataset(rebuild=args.rebuild_dataset)
    real_turns, _ = btr.extract_dataset(os.path.expanduser("~/.local/share/tau/sessions"), scope="interactive")
    real_rows = [{"prompt": t.user_turn, "label": t.label, "source": "tau_real"} for t in real_turns]
    all_rows = pub_rows + real_rows

    counts = {c: sum(1 for r in all_rows if r["label"] == c) for c in ("off", "low", "high")}
    pub_counts = {c: sum(1 for r in pub_rows if r["label"] == c) for c in ("off", "low", "high")}
    print(f"Dataset ready: public+FR/EN={len(pub_rows)} {pub_counts} | real_tau={len(real_rows)} | total={len(all_rows)} {counts}", flush=True)

    X, y, lex, is_real, lengths = extract_activations(all_rows, args.port, DEFAULT_CONFIG, rebuild=args.rebuild_acts)
    pub_mask = is_real == 0
    real_mask = is_real == 1

    # 1. Scale Test: 5-fold CV on Public+Deconfounded (N ~ 1,380)
    print("\n=== 1. 5-Fold Stratified CV on Public + Deconfounded FR/EN (N=%d) ===" % int(np.sum(pub_mask)))
    X_len = np.log1p(lengths[pub_mask].astype(np.float64))[:, None]
    p_len = predict_with_gate(cv_probs(X_len, y[pub_mask], reg=1.0))
    print("  Length-only baseline : acc=%5.1f%% | over=%4.1f%% | under=%4.1f%% | high->off=%4.1f%%" % tuple(v * 100 for v in metrics_of(y[pub_mask], p_len)))
    print("  Lexical FR+EN        : acc=%5.1f%% | over=%4.1f%% | under=%4.1f%% | high->off=%4.1f%%" % tuple(v * 100 for v in metrics_of(y[pub_mask], lex[pub_mask])))
    for reg in (5.0, 20.0, 50.0, 150.0):
        probs = cv_probs(X[pub_mask], y[pub_mask], reg=reg)
        preds = predict_with_gate(probs)
        print("  result_norm reg=%5.1f: acc=%5.1f%% | over=%4.1f%% | under=%4.1f%% | high->off=%4.1f%%" % ((reg,) + tuple(v * 100 for v in metrics_of(y[pub_mask], preds))))

    # 2. Zero-Shot OOD Transfer: Train ONLY on Public+Deconfounded -> Test on 242 unseen real `tau` turns
    print("\n=== 2. ZERO-SHOT OOD Transfer (Train public N=%d -> Test unseen real tau N=%d) ===" % (int(np.sum(pub_mask)), int(np.sum(real_mask))))
    mu = X[pub_mask].mean(axis=0, keepdims=True)
    sd = X[pub_mask].std(axis=0, keepdims=True) + 1e-6
    Xtr = (X[pub_mask] - mu) / sd
    Xte = (X[real_mask] - mu) / sd
    print("  Lexical FR+EN (real) : acc=%5.1f%% | over=%4.1f%% | under=%4.1f%% | high->off=%4.1f%%" % tuple(v * 100 for v in metrics_of(y[real_mask], lex[real_mask])))
    for reg in (20.0, 50.0, 150.0):
        W, b = fit_l2_logreg(Xtr, y[pub_mask], reg=reg)
        probs = softmax(Xte @ W + b)
        for gate in (0.0, 0.70, 0.85):
            preds = predict_with_gate(probs, off_thresh=gate)
            print("  OOD reg=%5.1f gate=%.2f: acc=%5.1f%% | over=%4.1f%% | under=%4.1f%% | high->off=%4.1f%%" % ((reg, gate) + tuple(v * 100 for v in metrics_of(y[real_mask], preds))))

    # 3. Combined 5-Fold CV (All N ~ 1,620) + Confidence-Gated Safety Curve
    print("\n=== 3. Combined 5-Fold CV (All N=%d) + Confidence Gate P(off) >= tau ===" % len(y))
    probs_all = cv_probs(X, y, reg=50.0)
    for gate in (0.0, 0.55, 0.65, 0.75, 0.85):
        preds = predict_with_gate(probs_all, off_thresh=gate)
        acc, over, under, hi_off = metrics_of(y, preds)
        # Also report accuracy specifically on the 242 real tau subset (held-out inside CV folds)
        r_acc, _, r_under, r_hioff = metrics_of(y[real_mask], preds[real_mask])
        print("  gate=%.2f -> ALL acc=%5.1f%% (high->off=%4.1f%%) | REAL_TAU acc=%5.1f%% (under=%4.1f%%, high->off=%4.1f%%)" % (
            gate, acc * 100, hi_off * 100, r_acc * 100, r_under * 100, r_hioff * 100,
        ))

    # 4. Learning Curve (N = 200, 400, 800, 1200, full)
    print("\n=== 4. Learning Curve (5-Fold CV, reg=50.0) ===")
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(y))
    for n_sub in (200, 400, 800, 1200, len(y)):
        if n_sub > len(y):
            continue
        sub = perm[:n_sub]
        p_sub = predict_with_gate(cv_probs(X[sub], y[sub], reg=50.0))
        acc, _, _, hi_off = metrics_of(y[sub], p_sub)
        print("  N=%4d -> acc=%5.1f%% | high->off=%4.1f%%" % (n_sub, acc * 100, hi_off * 100))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
