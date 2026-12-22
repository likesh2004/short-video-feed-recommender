"""Standalone feed simulation module for Path B (Two-Tower v2 + FAISS -> MMOE v2)."""

import argparse
import os
import pickle
from pathlib import Path

import faiss
import gradio as gr
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from deepctr_torch.inputs import DenseFeat, SparseFeat, VarLenSparseFeat
from deepctr_torch.models import MMOE

DEFAULT_ART_DIR = os.getenv("KUAIRAND_ART_DIR", "/content/drive/MyDrive/KuaiRand-feed/artifacts")
VIDEO_COL_NAMES = [
    "video_id", "author_id", "music_id", "music_type", "upload_type",
    "primary_tag", "duration_ms", "video_age_days", "server_width", "server_height",
]
OUTPUT_COLS = ["video_id", "author_id", "orig_tag", "p_click", "p_lv", "p_like", "score"]


class TwoTower(nn.Module):
    """Exact Two-Tower v2 architecture matching kuairand_mmoe.ipynb."""

    def __init__(self, n_u, n_v, n_a, n_t, dim=64):
        super().__init__()
        self.u_emb = nn.Embedding(n_u, 32)
        self.v_emb = nn.Embedding(n_v, 32, padding_idx=0)
        self.a_emb = nn.Embedding(n_a, 16)
        self.t_emb = nn.Embedding(n_t, 16)
        self.u_net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, dim))
        self.v_net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, dim))

    def user_vec(self, u, h):
        m = (h != 0).unsqueeze(-1)
        h_avg = (self.v_emb(h) * m).sum(1) / m.sum(1).clamp(min=1)
        return F.normalize(self.u_net(torch.cat([self.u_emb(u), h_avg], dim=-1)), dim=-1)

    def video_vec(self, v, a, t):
        return F.normalize(self.v_net(torch.cat([self.v_emb(v), self.a_emb(a), self.t_emb(t)], dim=-1)), dim=-1)


class MMOEFeedSimulator:
    """Loads saved Path B artifacts and serves hybrid Two-Tower + FAISS -> MMOE v2 recommendations."""

    def __init__(self, art_dir=DEFAULT_ART_DIR, device=None):
        self.art_dir = Path(art_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        bundle = pickle.load(open(self.art_dir / "path_b_bundle.pkl", "rb"))
        encoders = pickle.load(open(self.art_dir / "encoders.pkl", "rb"))

        self.cat_cols = bundle["cat_cols"]
        self.num_cols = bundle["num_cols"]
        self.vocab_sizes = bundle["vocab_sizes"]
        self.scalers = bundle["scalers"]
        self.targets = bundle["targets"]
        self.inv_tag = {v: k for k, v in encoders["primary_tag"].items()}

        feat_columns = (
            [SparseFeat(c, self.vocab_sizes[c], embedding_dim=8, embedding_name=c) for c in self.cat_cols]
            + [DenseFeat(c, 1) for c in self.num_cols]
            + [
                VarLenSparseFeat(
                    SparseFeat("hist_video_id", self.vocab_sizes["video_id"], 8, embedding_name="video_id"),
                    maxlen=20,
                    length_name="seq_length",
                )
            ]
        )

        self.mmoe = MMOE(
            feat_columns,
            dnn_dropout=0.3,
            l2_reg_embedding=1e-3,
            l2_reg_dnn=1e-4,
            task_types=["binary"] * len(self.targets),
            task_names=self.targets,
            device=self.device,
        )
        self.mmoe.load_state_dict(bundle["mmoe_state_dict"])
        self.mmoe.eval()

        self.tt = TwoTower(
            self.vocab_sizes["user_id"],
            self.vocab_sizes["video_id"],
            self.vocab_sizes["author_id"],
            self.vocab_sizes["primary_tag"],
        ).to(self.device)
        self.tt.load_state_dict(bundle["two_tower_state_dict"])
        self.tt.eval()

        self.index = faiss.read_index(str(self.art_dir / "faiss_index.bin"))
        self.cands = pd.read_parquet(self.art_dir / "cands.parquet")
        self.user_profiles = pd.read_parquet(self.art_dir / "user_profiles.parquet")
        self.u_lookup = self.user_profiles.set_index("user_id", drop=False)
        self.default_user = int(self.user_profiles["user_id"].iloc[0])
        self.vid_cols = [c for c in VIDEO_COL_NAMES if c in self.cands.columns]

        train_path = self.art_dir / "train.parquet"
        if train_path.exists():
            train = pd.read_parquet(train_path, columns=["video_id", "long_view"])
            pop_vids = train[train["video_id"] != 0].groupby("video_id")["long_view"].sum().nlargest(50).index
            self.pop_pool = self.cands[self.cands["video_id"].isin(pop_vids)]
        else:
            print("Note: train.parquet not found; using first 50 candidates as popularity fallback.")
            self.pop_pool = self.cands.head(50)

    def _make_hist_array(self, hist_list):
        hist = np.zeros((1, 20), dtype=np.int32)
        recent = (hist_list or [])[-20:]
        if recent:
            hist[0, :len(recent)] = recent
        return hist

    def _make_input(self, df, hist_mat):
        d = {c: df[c].values for c in self.cat_cols}
        for c in self.num_cols:
            mu, sd = self.scalers[c]
            d[c] = ((df[c].fillna(mu).values - mu) / sd).astype("float32")
        d["hist_video_id"] = hist_mat
        d["seq_length"] = (hist_mat != 0).sum(axis=1).astype("int32")
        return d

    def retrieve(self, user_id, hist_list=None, seen_set=None, faiss_k=150):
        """Hybrid retrieval: faiss_k Two-Tower candidates + 50 popular Train videos."""
        u = int(user_id) if (user_id is not None and int(user_id) in self.u_lookup.index) else 0
        hist = self._make_hist_array(hist_list)
        seen = seen_set or set()

        with torch.no_grad():
            u_vec = self.tt.user_vec(
                torch.tensor([u], dtype=torch.long, device=self.device),
                torch.tensor(hist, dtype=torch.long, device=self.device),
            ).cpu().numpy().astype("float32")
        _, idx = self.index.search(u_vec, faiss_k)
        pool = pd.concat([self.cands.iloc[idx[0]], self.pop_pool]).drop_duplicates("video_id")
        return pool[~pool["video_id"].isin(seen)].copy(), hist, u

    def _diverse_top_k(self, pool, k):
        chosen, last_author = [], None
        for _, row in pool.iterrows():
            if row["author_id"] != last_author:
                chosen.append(row)
                last_author = row["author_id"]
            if len(chosen) == k:
                break
        if not chosen:
            return pd.DataFrame(columns=OUTPUT_COLS)
        return pd.DataFrame(chosen)[OUTPUT_COLS].round(4)

    def score_pool(self, user_id, pool, hist_list=None):
        """Scores an explicit candidate DataFrame using MMOE v2."""
        if len(pool) == 0:
            return pd.DataFrame(columns=OUTPUT_COLS)

        u = int(user_id) if (user_id is not None and int(user_id) in self.u_lookup.index) else 0
        hist = self._make_hist_array(hist_list)
        base_u = self.u_lookup.loc[u] if u in self.u_lookup.index else self.u_lookup.iloc[0]

        scored = pool.copy()
        for c in set(self.cat_cols + self.num_cols):
            if c not in self.vid_cols:
                scored[c] = base_u[c]
        scored["user_id"] = u

        preds = self.mmoe.predict(self._make_input(scored, np.repeat(hist, len(scored), axis=0)), batch_size=512)
        scored["p_click"], scored["p_lv"], scored["p_like"] = preds[:, 0], preds[:, 1], preds[:, 2]
        scored["orig_tag"] = scored["primary_tag"].map(self.inv_tag)
        scored["score"] = (scored["p_click"] ** 0.5) * scored["p_lv"] * (1.0 + 3.0 * scored["p_like"])
        return scored.sort_values("score", ascending=False)

    def recommend(self, user_id, hist_list=None, seen_set=None, k=10):
        """Runs full hybrid retrieval -> MMOE v2 ranking -> diversity re-ranking."""
        pool, _, u = self.retrieve(user_id, hist_list=hist_list, seen_set=seen_set)
        scored = self.score_pool(u, pool, hist_list=hist_list)
        return self._diverse_top_k(scored, int(k))


def build_app(sim: MMOEFeedSimulator):
    """Builds the standalone Gradio simulation UI for Path B (Two-Tower + FAISS -> MMOE v2)."""
    with gr.Blocks(title="KuaiRand-1K Simulator — MMOE v2") as demo:
        gr.Markdown("### KuaiRand-1K Feed Simulator — Path B (`Two-Tower + FAISS` → `MMOE v2`)")
        with gr.Row():
            uid_in = gr.Number(value=sim.default_user, label="Encoded user_id (0 = guest)")
            k_in = gr.Slider(minimum=5, maximum=20, value=10, step=1, label="Top K")
            vid_in = gr.Number(value=0, label="video_id to interact with")

        hist_s, seen_s = gr.State([]), gr.State(set())
        status = gr.Textbox(value="History: [] | Seen: 0", label="Live User Session", interactive=False)
        out = gr.Dataframe(label="Top-K Feed (MMOE v2)")

        def fmt_status(h, s, note=""):
            prefix = f"{note} | " if note else ""
            return f"{prefix}History ({len(h)}): {h[-10:]} | Seen: {len(s)}"

        def get_feed(u, k, h, s):
            return sim.recommend(u, h, s, int(k)), fmt_status(h, s)

        def on_interact(u, v, k, h, s, act):
            vid = int(v) if v is not None else 0
            new_s = (s | {vid}) if vid != 0 else s
            new_h = (h + [vid])[-20:] if (act in ("Watch Long", "Like") and vid != 0) else h
            return sim.recommend(u, new_h, new_s, int(k)), new_h, new_s, fmt_status(new_h, new_s, f"{act} {vid}")

        def reset_session(u, k):
            return sim.recommend(u, [], set(), int(k)), [], set(), "Session reset | History (0): [] | Seen: 0"

        with gr.Row():
            gr.Button("Get Feed", variant="primary").click(get_feed, [uid_in, k_in, hist_s, seen_s], [out, status])
            gr.Button("Watch Long").click(
                lambda u, v, k, h, s: on_interact(u, v, k, h, s, "Watch Long"),
                [uid_in, vid_in, k_in, hist_s, seen_s],
                [out, hist_s, seen_s, status],
            )
            gr.Button("Like").click(
                lambda u, v, k, h, s: on_interact(u, v, k, h, s, "Like"),
                [uid_in, vid_in, k_in, hist_s, seen_s],
                [out, hist_s, seen_s, status],
            )
            gr.Button("Skip").click(
                lambda u, v, k, h, s: on_interact(u, v, k, h, s, "Skip"),
                [uid_in, vid_in, k_in, hist_s, seen_s],
                [out, hist_s, seen_s, status],
            )
            gr.Button("Reset Session").click(reset_session, [uid_in, k_in], [out, hist_s, seen_s, status])

    return demo


def main():
    parser = argparse.ArgumentParser(description="Run standalone MMOE v2 feed simulator.")
    parser.add_argument("--art-dir", default=DEFAULT_ART_DIR, help="Path to artifacts directory.")
    parser.add_argument("--share", action="store_true", default="COLAB_RELEASE_TAG" in os.environ)
    args = parser.parse_args()

    sim = MMOEFeedSimulator(art_dir=args.art_dir)
    demo = build_app(sim)
    demo.launch(share=args.share, show_error=True)


if __name__ == "__main__":
    main()
