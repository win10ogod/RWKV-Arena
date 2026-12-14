# RWKV-7 Arena

在 Ikemen GO 跑真人對 AI、模型自我對戰和自動強化學習。Windows 可直接執行。百場模式會用一個 10×10 視窗顯示同一批 100 場比賽，並把畫面、遊戲音效和更新結果錄成 MP4。

## 開始使用

將整個 `rwkv_arena` 目錄放在遊戲根目錄，和 `chars`、`data`、`stages`、`save`、`external` 並列。這套工具使用獨立的快速對戰引擎 `bin/ik-arena.exe`。原本的遊戲入口仍可照常使用。

| 在 Windows 雙擊 | 作用 |
| --- | --- |
| `play_duelist.cmd` | 挑戰 Dantès 專項模型，預設你控制右側，沿用 P1 按鍵 |
| `watch_duelist.cmd` | 看模型挑戰作者「狂最上位」第 11 色，先取兩勝 |
| `train_duelist.cmd` | 由視聽基礎權重訓練連續動作選擇並用多回合試打校準 |
| `play_temporal.cmd` | 你用原本 P1 的按鍵控制右側 P2，逐步回報模型控制左側 P1。優先讀取選定的 `runs/temporal/selected.pt`，其次是 `weights.pt` |
| `train_temporal.cmd` | 24 場分兩側對電腦練習，每次增加 32 組，寫入 `runs/temporal` |
| `train_temporal_100.cmd` | 逐步回報的 100 場自我對戰，開啟預覽與錄影，寫入獨立的 `runs/temporal-100` |
| `train_100.cmd` | 同步跑 100 場自我對戰，顯示並錄製一組，更新 `runs/hundred` |
| `play_100.cmd` | 你控制 P1，百場訓練權重控制 P2 |
| `train_live.cmd` | 顯示並錄製一般訓練的一組，預設 4 場 |
| `train.cmd` | 繼續一般訓練 100 組，預設 4 場並行，無預覽與錄影 |
| `play.cmd` | 你控制 P1，一般訓練權重控制 P2 |
| `watch.cmd` | 在遊戲視窗觀看兩名模型玩家對戰 |

Dantès 專項需要本機角色檔與支援多回合驗證的引擎。由舊版升級請先執行 `python build_engine.py`。詳見[專項模型、色號和驗證方式](DUELIST.md)。

一般訓練使用 `runs/default`。第一次啟動百場模式會優先讀取一般訓練的 `weights.pt` 作為起點。沒有該檔案時會隨機初始化。已有 `latest.pt` 時，訓練腳本自動從各自的上次完整更新繼續。初始策略的動作會很隨機，實戰能力需要另做評估。

逐步回報的兩個訓練入口會優先續訓各自的存檔。新建訓練時可從原百場的 `runs/hundred/weights.pt` 起步。新建逐步回報百場時，若已有 `runs/temporal/selected.pt` 就優先用這份。沒找到起始權重時會隨機初始化。若要玩最新一組，執行 `play_temporal.cmd --weights runs/temporal/weights.pt`。繼續訓練不會覆寫 `selected.pt`。

若想讓新版 AI 控制 P2，執行 `play_temporal.cmd --opponent human`。真人的操作沿用遊戲 `save/config.json` 的 P1 設定。範例配置用 WASD 移動，JKL 和 UIO 出招。

對戰或觀戰時，按 Esc 或關閉遊戲視窗會取消比賽，不記勝負。更新原始碼後若仍使用舊引擎，請執行 `python build_engine.py`，讓引擎能傳送取消訊號。訓練預覽按 Q 或 Esc 會關閉預覽，等這組完成後停止。Ctrl+C 可中斷訓練，先前完成的存檔會保留。

## 從原始碼安裝

已建好引擎並安裝依賴的電腦可離線訓練、讀檔和對戰。原始碼包的初次安裝需要網路、Python 3.11、Git、Go 1.23 以上和可供 cgo 使用的 C 編譯器。Windows 使用 64 位元 MinGW-w64，建議 GCC 13。指定編譯器時可先在命令提示字元設定 `set CC=D:\mingw64\bin\gcc.exe`。需要 OpenGL 2.1 及可用的圖形工作階段。

在 `rwkv_arena` 目錄執行下列命令。需要 GPU 時請先安裝適合驅動程式的 [PyTorch CUDA 套件](https://pytorch.org/get-started/locally/)。預設會顯示選用的裝置，指定 `--device cuda` 可要求 CUDA。

```bat
python -m pip install -r requirements-view.txt
python build_engine.py
python -m unittest discover -s tests -v
train_live.cmd
```

只做無預覽、無錄影的訓練與對戰可用 `requirements.txt`。建置器在暫存目錄下載 [Ikemen GO 固定版本](https://github.com/ikemen-engine/Ikemen-GO/commit/d7c7178022d66bed49f2cf6bd22d0ecfe62ebbf5)，套用 `engine/arena.patch` 和 `engine/arena.go`。建置完成後只需保留獨立執行檔。Linux 需另裝 ALSA、OpenGL、X11、Xext、Xrandr、Xinerama、Xcursor、Xi、Xxf86vm 開發套件，以及 pkg-config。中文預覽使用文泉驛正黑，無實體螢幕時可用 `xvfb-run -a python3 -m arena train --run runs/linux --updates 1`。

## 設定比賽與訓練

預設讀取本機的角色、場景與快速對戰 Lua。其他遊戲包請在新訓練目錄明確指定自己的 .def 檔，並使用相容的腳本與資源。所有路徑以遊戲目錄為基準。完整參數見 `python -m arena train --help` 和 `python -m arena play --help`。

```bat
train_100.cmd --updates 3
train.cmd --run runs/my-match --workers 8 --lanes 2 --updates 10 --opponent cpu --level 4 --p1 "chars/ElseA/Akatsuki/Akatsuki.def" --p2 "chars/ElseA/Chipp/Chipp.def" --stage "stages/2.5D/TrainingRoom.def"
train.cmd --run runs/my-match --updates 5
play.cmd --weights runs/my-match/weights.pt --opponent human
watch.cmd --weights runs/hundred/weights.pt
python -m arena train --run runs/new --init runs/hundred/weights.pt --workers 4 --updates 1 --record
```

* `--workers` 是一組同時維持的比賽數，最少兩場。`--lanes` 是每個渲染程序維持的比賽數，預設為場數除以 5 再向上取整。明確指定 1 可讓每場各自使用一個程序。設定過多程序會重複占用大量顯存。
* 百場腳本使用 5 個 Windows 程序，每個在同一條 OpenGL 執行緒上輪流推進 20 個遊戲世界，共享貼圖和唯讀音效。每場保留自己的 Lua、遊戲狀態、輸入、聲音混合器和隨機數狀態。每個決策時間點等所有尚未結束的比賽抵達後，批次推論。模型參數共享，每位玩家有獨立的遞迴記憶。
* 百場預設 192×108 渲染、20 秒遊戲倒數，普通訓練為 320×180、30 秒。遊戲的暫停計時效果可能延長實際回合。每 `--repeat` 個遊戲畫格決策一次，預設 4，即 15 Hz。預覽速度會隨硬體負載變動。
* `--chunk` 決定反向傳播分段長度，跨段帶入記憶，保留完整對戰。預設至多 4 場時為 32，更多場時為 `max(2, 128 // workers)`。原版百場腳本指定 2。逐步回報百場腳本指定 16，每次反向傳播處理 8 場，保留完整的 100 場採樣與整組優勢。顯存不足可在新目錄調整分段長度或程序拓撲。沒有自動降場數的機制。
* `--updates` 是本次要額外完成的組數。每組預設更新兩個 epoch。直接使用 Python 時以 `--resume` 續訓，變更對戰或訓練設定時使用新 `--run` 和 `--init`。同一目錄限制一個寫入者。引擎逾時、封包損壞或提前離開會使該組報錯，詳細原因見 `worker-*.log`。

## 畫面與權重

每次啟動會建立時間戳目錄。啟用 `--record` 時，每組產生一段 1920×1200 的 H.264/AAC 影片。畫面直接來自遊戲渲染器，音軌取編號最小且仍在進行的一場。切換場次時音效會跟著切換。預設以模擬時間播放，權重更新與儲存畫面分別停留約一秒與兩秒。若 `repeat` 大於 8，音訊觀測窗無法覆蓋的部分以靜音填補。

| 檔案 | 用途 |
| --- | --- |
| `weights.pt` | 可複製到另一部電腦離線推論的模型、架構與比賽設定 |
| `latest.pt`、`previous.pt` | 本次及上次完整訓練狀態，包含 AdamW、步數與 PyTorch 隨機數狀態 |
| `initial.pt` | 該次訓練起始權重 |
| `時間戳/group-*.mp4`、`group-*.json` | 影片及抽樣時的活動場數、不同畫面數和決策總數 |
| `時間戳/session.json`、`workers.json`、`metrics.jsonl` | 設定與版本、程序分配、每場勝負、血量、分數與更新指標 |
| `時間戳/sample.npz` | 此工作階段最後一組的首幀、聲音、按鍵、策略輸出、血量、座位、探索偏移和有效長度 |

重新啟動會從下一組開新對局。引擎、裝置與計算順序可能影響結果，不保證逐位元重現。長時間錄影需預留磁碟空間，未自動刪除歷史錄影。只載入可信來源的遊戲腳本及權重。

## 模型與學習方式

策略以 PyTorch 實作 [RWKV-7 Goose](https://arxiv.org/abs/2503.14456) 的 x070 遞迴結構。預設 3 層、寬度 128、每頭 64 維，合計 1,041,874 個參數。使用動態衰減、向量學習率、廣義 delta rule、第一層 value 混合、逐頭正規化、門控與平方 ReLU 通道混合。程式使用自己的視聽策略權重格式，沒有內附預訓練語言模型。

策略輸入為 160×90 RGB 畫面、最近 1,600 個 12 kHz 遊戲音效樣本、上次自己的按鍵和玩家位置編號。卷積網路保留空間資訊，音訊由加窗頻譜編碼。輸出為含中立的九種方向和九個可同時按下的動作鍵。模型不讀取座標、對手指令或記憶體中的血量。

訓練預設的 `--method outcome` 採用 [GRPO](https://arxiv.org/abs/2402.03300) 類的群組相對策略更新，使用環境回饋，無需人工標註、示範資料或價值網路。P1 回報等於勝負分數（勝 1、和 0、負 −1）加上對手損失的血量比例，再減去自己損失的比例。P2 回報取相反數。每組固定角色、場地與引擎種子，按玩家側別分開標準化。同分時相對優勢為零。完整回合按場等權，提早結束的尾段不計入損失。損失使用裁切的重要性比率、對收集資料時策略的精確 KL 和熵獎勵。自我對戰雙方都參與更新，`--opponent cpu` 訓練 P1，`--opponent cpu-p1` 訓練 P2。

`--method temporal` 使用長短期回報、同側排除自己的比較基準、訓練專用傷害預測頭與每局固定的探索偏移。可搭配 `--opponent both`，前半場次由 AI 控制 P1、後半控制 P2，各自對戰內建電腦。至少需要 4 場。v2 讀取 v1 權重時將兩側動作偏移初始化為零，保留既有網路參數。新格式需使用此版程式載入。詳見[演算法研究、訓練參數與成對評估](LEARNING.md)。

## 原始碼與授權

新增程式碼採 [Apache-2.0](LICENSE)。引擎補丁包含的上游程式碼保留 [Ikemen GO 的授權聲明](engine/IKEMEN-LICENSE.txt)。執行 `python pack_source.py` 只會打包列出的原始碼、測試、建置檔和授權。遊戲、角色、音樂、字型、場景、錄影、訓練紀錄及模型權重均留在本機，另行散布時須確認各自的權利與授權。
