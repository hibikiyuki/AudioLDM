"""音を1つずつ鳴らすための JavaScript（実験画面とアンケートで共通）。

別の音を鳴らしたら、前の音は自動で止める。同時に2つ聴くことはなく、
いちいち停止を押すのが探索の負担になるため。

止めた音は再生位置を頭に戻す（2026-11-27、study_v10・survey_v3）。
「ある音 → 別の音 → 最初の音に戻る」と聴き比べるとき、途中から鳴っても比べにくい。
同じ音を自分で一時停止して、また鳴らしたときだけは続きから鳴る（他の音を鳴らしていないので）。

**3つの方法とアンケートの全部に入れる。** 片方だけにすると聴取の手数に差が出て、
それ自体が測定対象（探索コスト）なので交絡になる。

このファイルは gradio も audioldm の他のモジュールも読まない（アンケートが軽く読み込めるように）。
"""

EXCLUSIVE_AUDIO_SNIPPET = """
  if (!window.__iecExclusiveAudioBound) {
    window.__iecExclusiveAudioBound = true;

    // Gradio 4.x の Audio は wavesurfer.js を使い、内部の <audio> 要素を
    // document.createElement("audio") で作るだけで **DOM に挿入しない**。
    // 切り離された要素のイベントは document まで伝播しないので、
    // document.addEventListener('play', ..., true) では拾えなかった。
    // → play() の呼び出し自体を差し替え、再生した要素を記録して他を止める。
    // wavesurfer は media の pause イベントを購読しているので（onMediaEvent("pause")）、
    // 外から pause しても再生ボタンの状態は正しく追従する。
    // 再生位置を戻すと timeupdate が出るので、波形の位置の表示も頭に戻る。
    var reg = new Set();
    window.__iecAudioRegistry = reg;              // 動作確認用
    var origPlay = HTMLMediaElement.prototype.play;
    HTMLMediaElement.prototype.play = function () {
      reg.add(this);
      reg.forEach(function (el) {
        if (el === this) return;
        try {
          if (!el.paused) el.pause();
          if (el.currentTime > 0) el.currentTime = 0;   // 止めた音は次に鳴らすとき頭から
        } catch (err) { /* 無視 */ }
      }, this);
      return origPlay.apply(this, arguments);
    };

    // DOM に挿入された素のプレイヤー（長尺生成の出力など）も押さえる。
    document.addEventListener('play', function (ev) {
      if (!(ev.target instanceof HTMLMediaElement)) return;
      reg.add(ev.target);
    }, true);

    console.log('[IEC] 排他再生を有効化しました（止めた音は頭に戻す）');
  }
"""

EXCLUSIVE_AUDIO_JS = "() => {" + EXCLUSIVE_AUDIO_SNIPPET + "}"
