"""参加者のタブが、実験の段階の切り替わりに自分でついていくための仕組み。

実験用の画面とアンケートは、同じポートで1つずつ起動し直す（scripts/run_self_trial.py）。
各画面に FOLLOW_HEAD を入れておくと、ページが数秒ごとに /config を確かめ、
  - サーバーが止まっている間は「次の画面を準備しています」を全面に出す（古い画面を押させない）
  - 別の画面が立ち上がったら（Gradio の app_id が変わったら）自分で読み込み直す
参加者に「再読み込みしてください」と頼まなくてよくなる。
"""

FOLLOW_HEAD = """
<style>
#stage-wait {
  position: fixed; inset: 0; z-index: 10000; display: none;
  align-items: center; justify-content: center; text-align: center;
  background: rgba(255, 255, 255, 0.94); color: #222;
  font-family: "Hiragino Sans", "Noto Sans JP", "Yu Gothic", "Meiryo", sans-serif;
  font-size: 22px; line-height: 1.8;
}
#stage-wait small { font-size: 15px; color: #666; }
@media (prefers-color-scheme: dark) { #stage-wait { background: rgba(20, 20, 20, 0.94); color: #eee; } }
</style>
<script>
(() => {
  let myId = null;
  const box = () => {
    let el = document.getElementById("stage-wait");
    if (!el && document.body) {
      el = document.createElement("div");
      el.id = "stage-wait";
      el.innerHTML = "次の画面を準備しています。<br><small>そのままお待ちください（自動で切り替わります）</small>";
      document.body.appendChild(el);
    }
    return el;
  };
  const show = (on) => { const el = box(); if (el) el.style.display = on ? "flex" : "none"; };
  window.stageFollowWait = () => show(true);
  async function tick() {
    // サーバーが止まる瞬間の問い合わせは返事が来ないことがあるので、3 秒で諦める
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 3000);
    try {
      const r = await fetch("config", { cache: "no-store", signal: ctl.signal });
      if (!r.ok) throw new Error(String(r.status));
      const c = await r.json();
      if (myId === null) {
        myId = (window.gradio_config && window.gradio_config.app_id) || c.app_id;
      }
      if (c.app_id !== myId) { location.reload(); return; }
    } catch (e) {
      show(true);
    } finally {
      clearTimeout(timer);
    }
    setTimeout(tick, 1500);
  }
  setTimeout(tick, 1500);
})();
</script>
"""
