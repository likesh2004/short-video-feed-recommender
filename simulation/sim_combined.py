import argparse
import os
import sys
from pathlib import Path

import gradio as gr
import pandas as pd

# allow running directly via python simulation/sim_combined.py
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.sim_lightgbm import DEFAULT_ART_DIR, LightGBMFeedSimulator
from simulation.sim_mmoe import MMOEFeedSimulator

MODE_MMOE = "MMOE"
MODE_LGBM = "LightGBM"
MODE_COMPARE = "Side-by-side"


# ranks the same retrieved candidate pool with both LightGBM and MMOE
class CombinedFeedSimulator:
    def __init__(self, art_dir=DEFAULT_ART_DIR):
        self.mmoe_sim = MMOEFeedSimulator(art_dir=art_dir)
        self.lgbm_sim = LightGBMFeedSimulator(art_dir=art_dir)
        self.default_user = self.mmoe_sim.default_user

    def recommend_both(self, user_id, hist_list=None, seen_set=None, k=10):
        pool, _, u = self.mmoe_sim.retrieve(user_id, hist_list=hist_list, seen_set=seen_set)
        k = int(k)

        scored_mmoe = self.mmoe_sim.score_pool(u, pool, hist_list=hist_list)
        scored_lgbm = self.lgbm_sim.score_pool(u, pool)

        feed_mmoe = self.mmoe_sim._diverse_top_k(scored_mmoe, k)
        feed_lgbm = self.lgbm_sim._diverse_top_k(scored_lgbm, k)
        return feed_lgbm, feed_mmoe


# Gradio interface for switching or comparing both rankers
def build_app(sim: CombinedFeedSimulator):
    with gr.Blocks(title="KuaiRand-1K Combined Simulator") as demo:
        gr.Markdown("### KuaiRand-1K Feed Simulator (LightGBM vs MMOE)")
        with gr.Row():
            uid_in = gr.Number(value=sim.default_user, label="user_id (0 = guest)")
            mode_in = gr.Radio([MODE_MMOE, MODE_LGBM, MODE_COMPARE], value=MODE_COMPARE, label="Mode")
            k_in = gr.Slider(minimum=5, maximum=20, value=10, step=1, label="Top K")
        vid_in = gr.Number(value=0, label="video_id")

        hist_s, seen_s = gr.State([]), gr.State(set())
        status = gr.Textbox(value="History: [] | Seen: 0", label="Session", interactive=False)

        with gr.Row():
            out_mmoe = gr.Dataframe(label="MMOE", visible=True)
            out_lgbm = gr.Dataframe(label="LightGBM", visible=True)

        def render(u, mode, k, h, s, note=""):
            feed_lgbm, feed_mmoe = sim.recommend_both(u, h, s, int(k))
            overlap = len(set(feed_lgbm["video_id"]) & set(feed_mmoe["video_id"]))
            prefix = f"{note} | " if note else ""
            msg = f"{prefix}Overlap: {overlap}/{int(k)} | History ({len(h)}): {h[-10:]} | Seen: {len(s)}"

            show_mmoe = mode in (MODE_MMOE, MODE_COMPARE)
            show_lgbm = mode in (MODE_LGBM, MODE_COMPARE)
            return (
                gr.update(value=feed_mmoe if show_mmoe else pd.DataFrame(), visible=show_mmoe),
                gr.update(value=feed_lgbm if show_lgbm else pd.DataFrame(), visible=show_lgbm),
                msg,
            )

        def on_interact(u, mode, v, k, h, s, act):
            vid = int(v) if v is not None else 0
            new_s = (s | {vid}) if vid != 0 else s
            new_h = (h + [vid])[-20:] if (act in ("Watch Long", "Like") and vid != 0) else h
            m_upd, l_upd, msg = render(u, mode, k, new_h, new_s, f"{act} {vid}")
            return m_upd, l_upd, new_h, new_s, msg

        def reset_session(u, mode, k):
            m_upd, l_upd, msg = render(u, mode, k, [], set(), "Reset")
            return m_upd, l_upd, [], set(), msg

        with gr.Row():
            gr.Button("Get Feed", variant="primary").click(
                render, [uid_in, mode_in, k_in, hist_s, seen_s], [out_mmoe, out_lgbm, status]
            )
            gr.Button("Watch Long").click(
                lambda u, m, v, k, h, s: on_interact(u, m, v, k, h, s, "Watch Long"),
                [uid_in, mode_in, vid_in, k_in, hist_s, seen_s],
                [out_mmoe, out_lgbm, hist_s, seen_s, status],
            )
            gr.Button("Like").click(
                lambda u, m, v, k, h, s: on_interact(u, m, v, k, h, s, "Like"),
                [uid_in, mode_in, vid_in, k_in, hist_s, seen_s],
                [out_mmoe, out_lgbm, hist_s, seen_s, status],
            )
            gr.Button("Skip").click(
                lambda u, m, v, k, h, s: on_interact(u, m, v, k, h, s, "Skip"),
                [uid_in, mode_in, vid_in, k_in, hist_s, seen_s],
                [out_mmoe, out_lgbm, hist_s, seen_s, status],
            )
            gr.Button("Reset Session").click(
                reset_session, [uid_in, mode_in, k_in], [out_mmoe, out_lgbm, hist_s, seen_s, status]
            )

        mode_in.change(render, [uid_in, mode_in, k_in, hist_s, seen_s], [out_mmoe, out_lgbm, status])

    return demo


# CLI entrypoint
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--art-dir", default=DEFAULT_ART_DIR)
    parser.add_argument("--share", action="store_true", default="COLAB_RELEASE_TAG" in os.environ)
    args = parser.parse_args()

    sim = CombinedFeedSimulator(art_dir=args.art_dir)
    build_app(sim).launch(share=args.share, show_error=True)


if __name__ == "__main__":
    main()
