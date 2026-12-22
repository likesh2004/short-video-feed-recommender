"""Standalone feed simulation module for Path A (Multi-Signal LightGBM)."""

import argparse
import os
import pickle
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

DEFAULT_ART_DIR = os.getenv("KUAIRAND_ART_DIR", "/content/drive/MyDrive/KuaiRand-feed/artifacts")
VIDEO_COL_NAMES = [
    "video_id", "author_id", "music_id", "music_type", "upload_type",
    "primary_tag", "duration_ms", "video_age_days", "server_width", "server_height",
]
OUTPUT_COLS = ["video_id", "author_id", "orig_tag", "p_click", "p_lv", "p_like", "est_sec", "score"]


class LightGBMFeedSimulator:
    """Loads saved Path A LightGBM artifacts and serves ranked Top-K recommendations."""

    def __init__(self, art_dir=DEFAULT_ART_DIR, pool_size=500):
        self.art_dir = Path(art_dir)
        bundle = pickle.load(open(self.art_dir / "path_a_lgbm.pkl", "rb"))
        encoders = pickle.load(open(self.art_dir / "encoders.pkl", "rb"))

        self.models = bundle["models"]
        self.weights = bundle["weights"]
        self.norm_stats = bundle["norm_stats"]
        self.feat_cols = bundle["feat_cols"]
        self.inv_tag = {v: k for k, v in encoders["primary_tag"].items()}

        train_path = self.art_dir / "train.parquet"
        if train_path.exists():
            train = pd.read_parquet(train_path)
            top_vids = train[train["video_id"] != 0]["video_id"].value_counts().head(pool_size).index
            self.cands = (
                train[train["video_id"].isin(top_vids)]
                .drop_duplicates("video_id", keep="last")
                .reset_index(drop=True)
            )
            self.user_profiles = train.drop_duplicates("user_id", keep="last").reset_index(drop=True)
            self.default_user = int(train["user_id"].value_counts().index[0])
        else:
            cands = pd.read_parquet(self.art_dir / "cands.parquet")
            self.cands = cands.head(pool_size).reset_index(drop=True)
            self.user_profiles = pd.read_parquet(self.art_dir / "user_profiles.parquet")
            self.default_user = int(self.user_profiles["user_id"].iloc[0])

        self.u_lookup = self.user_profiles.set_index("user_id", drop=False)
        self.vid_cols = [c for c in VIDEO_COL_NAMES if c in self.cands.columns]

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

    def score_pool(self, user_id, pool):
        """Scores an explicit candidate DataFrame using all 4 Path A LightGBM models."""
        if len(pool) == 0:
            return pd.DataFrame(columns=OUTPUT_COLS)

        u = int(user_id) if (user_id is not None and int(user_id) in self.u_lookup.index) else 0
        base_u = self.u_lookup.loc[u] if u in self.u_lookup.index else self.u_lookup.iloc[0]

        scored = pool.copy()
        for c in self.feat_cols:
            if c not in self.vid_cols:
                scored[c] = base_u[c]
        scored["user_id"] = u

        preds = {t: self.models[t].predict_proba(scored[self.feat_cols])[:, 1] for t in ["is_click", "long_view", "is_like"]}
        preds["watch_time"] = self.models["watch_time"].predict(scored[self.feat_cols])

        scored["p_click"] = preds["is_click"]
        scored["p_lv"] = preds["long_view"]
        scored["p_like"] = preds["is_like"]
        scored["est_sec"] = np.expm1(np.clip(preds["watch_time"], 0, None)) / 1000.0
        scored["orig_tag"] = scored["primary_tag"].map(self.inv_tag)
        scored["score"] = sum(
            w * (preds[col] - self.norm_stats[col][0]) / self.norm_stats[col][1]
            for col, w in self.weights.items()
        )
        return scored.sort_values("score", ascending=False)

    def recommend(self, user_id, seen_set=None, k=10):
        """Returns a diverse Top-K feed from the active LightGBM candidate pool."""
        seen = seen_set or set()
        pool = self.cands[~self.cands["video_id"].isin(seen)]
        scored = self.score_pool(user_id, pool)
        return self._diverse_top_k(scored, int(k))


def build_app(sim: LightGBMFeedSimulator):
    """Builds the standalone Gradio simulation UI for Path A (LightGBM)."""
    with gr.Blocks(title="KuaiRand-1K Simulator — LightGBM") as demo:
        gr.Markdown("### KuaiRand-1K Feed Simulator — Path A (Multi-Signal LightGBM)")
        with gr.Row():
            uid_in = gr.Number(value=sim.default_user, label="Encoded user_id (0 = guest)")
            k_in = gr.Slider(minimum=5, maximum=20, value=10, step=1, label="Top K")
            vid_in = gr.Number(value=0, label="video_id to mark as seen/skip")

        seen_s = gr.State(set())
        status = gr.Textbox(value="Seen count: 0", label="Session Status", interactive=False)
        out = gr.Dataframe(label="Top-K Feed (LightGBM)")

        def get_feed(u, k, s):
            return sim.recommend(u, s, int(k)), f"Seen count: {len(s)}"

        def mark_seen(u, v, k, s):
            vid = int(v) if v is not None else 0
            new_s = (s | {vid}) if vid != 0 else s
            return sim.recommend(u, new_s, int(k)), new_s, f"Seen count: {len(new_s)} (skipped video_id={vid})"

        def reset_session(u, k):
            empty = set()
            return sim.recommend(u, empty, int(k)), empty, "Session reset | Seen count: 0"

        with gr.Row():
            gr.Button("Get Feed", variant="primary").click(get_feed, [uid_in, k_in, seen_s], [out, status])
            gr.Button("Skip / Seen").click(mark_seen, [uid_in, vid_in, k_in, seen_s], [out, seen_s, status])
            gr.Button("Reset Session").click(reset_session, [uid_in, k_in], [out, seen_s, status])

    return demo


def main():
    parser = argparse.ArgumentParser(description="Run standalone LightGBM feed simulator.")
    parser.add_argument("--art-dir", default=DEFAULT_ART_DIR, help="Path to artifacts directory.")
    parser.add_argument("--share", action="store_true", default="COLAB_RELEASE_TAG" in os.environ)
    args = parser.parse_args()

    sim = LightGBMFeedSimulator(art_dir=args.art_dir)
    demo = build_app(sim)
    demo.launch(share=args.share, show_error=True)


if __name__ == "__main__":
    main()
