# Dantès 專項對戰與狂最上位驗證

這個模型把既有 RWKV-7 的視聽記憶接到連續指令選擇器。預設讓模型控制 P1 的 EDEN-DIRTY-MIX v1.3b Dantès 第 12 色。這個色號本身有護甲與強化，成績只代表該角色配置和模型組合。角色色號和對戰座位是兩個獨立的設定。

## 開始

| 入口 | 用途 |
| --- | --- |
| `play_duelist.cmd` | 在右側挑戰專項模型。沿用平常的 P1 鍵盤或手把 |
| `watch_duelist.cmd` | 觀看第 12 色模型挑戰第 11 色狂最上位電腦 |
| `watch_duelist.cmd --enemy-color 10` | 換第 10 色狂最上位 |
| `watch_duelist.cmd --enemy-color 12` | 觀看原生第 12 色擊破挑戰 |
| `train_duelist.cmd` | 重新訓練並做完整回合的防禦試打，已有目錄時另建目錄 |

啟動前須有這個版本的引擎、相容的本機遊戲和權重。從舊版升級須執行 `python build_engine.py`。只下載原始碼時，先依 [README](README.md) 安裝環境，訓練或準備一份原版或逐步回報 RWKV-7 的推論檔。沒有 `runs/temporal/selected.pt` 時，請用 `train_duelist.cmd --base runs/temporal/weights.pt` 指定基礎模型。新訓練的路徑會在結束時印出，另存目錄的權重可用 `--weights` 載入。

預設載入 `runs/duelist/counter.pt`，它包含完整的視聽編碼器、RWKV-7 狀態更新參數、動作選擇器和反擊節奏。第一版的 24 組操作策略保存在 `runs/duelist/weights.pt`。這兩份檔案用 `duel.py` 或 `challenge.py` 開啟。可用 `play_duelist.cmd --human "chars/ElseA/Akatsuki/Akatsuki.def" --enemy-color 1` 換自己操控的角色。若要讓模型也用第 11 色，可加 `--actor-color 11`。

## 角色配置

依據本機 `chars/ElseK/dantes_eden-mix/memo.txt` 的 115–141 行與同目錄作者說明。實際參數由版本限定的角色設定和引擎診斷雙重核對。不同社群會另外區分狂上限、準神等級，參見 [MUGEN 社群的角色強度分類](https://w.atwiki.jp/niconicomugen/pages/2849.html)。單一角色賽果不作全角色排名。

| 電腦版本 | 設定及檢查 |
| --- | --- |
| 10、11 色 | `dantes-top`，在暫存副本關閉連段補正，覺醒設 2、性能強化 1、回氣 10。其餘依作者設定。遊戲 AI 8、角色 AI 9、盾 8。第二局起查覺醒旗標 |
| 12 色 | `dantes-challenge`，原生擊破挑戰。使用自動設定，核對強化碼 323、起始護甲 9999、AI 9。另列結果 |
| SU-Shiki、Thunder-Akatsuki | `nanaya`，僅在對手的暫存副本開啟作者 AI。第 7 至 12 色依各自的 `强度设定.txt` 屬狂中。遊戲包有自己的攻擊力設定 |

模型方使用原角色檔。Dantès 的遊戲 AI 必須為 0、角色內建 AI 標記必須為 −1，任何不符都會導致正式報告失敗。第 12 色的護甲、常駐覺醒等屬原角色能力。無操作對照保留這些能力，用來確認只靠被動能力能否取勝。特殊配置依賴本機版本的 .def 和參數檔雜湊；若版本不同，請先核對角色來源與設定。遊戲素材及更動後的暫存角色檔不放入原始碼包。

## 如何學習

1. 以 `train_duelist.py` 凍結基礎模型，用既有的 RGB、遊戲聲音、座位及自己前一步按鍵更新 RWKV-7。每 6 個遊戲畫格採樣，每 8 次採樣選擇完整指令。多步指令採絕對方向，模型看不到引擎朝向、對手指令或血量變數。
2. 以真實對局的後續淨傷害及終局勝負訓練 24 類線性輸出。參考 [Advantage-Weighted Regression](https://arxiv.org/abs/1910.00177) 的加權策略學習。這裡採用經驗回報減去樣本平均，按指令出現次數平衡權重，未另擬合價值函數。訓練使用短局，正式挑戰則包含覺醒後的回合。
3. `refine_duelist.py` 比較八種輸入節奏的先取兩勝試打。只保留有訓練過且實際兩局全勝的指令，依平均血量差校準偏移。單次試打存在運氣成分。本機第二版保留四個選項，執行 8 次採樣後觀察 40 次採樣，期間繼續以視聽輸入更新記憶並送出中立鍵。這段等待是針對反擊風險設定的固定節奏。
4. 訓練、校準及正式挑戰使用獨立種子。勝負只接受引擎結果。診斷寫入 stderr，動作網路沒有讀取診斷資料的介面。出現未完成、設定錯誤、按鍵超界或結果衝突時，請依報告及引擎日誌排查，勿把該批算成勝局。

## 重現挑戰

在本目錄執行下列命令。每個輸出目錄只能使用一次。將 `--enemy-color 10` 改為 11 可測另一個狂最上位設定，12 為擊破挑戰。每場建立獨立世界，多回合沿用引擎原生局間狀態。測試採用 192×108 渲染，顯示模式預設 1280×720，縮放和演算順序可能影響結果。

```bat
python challenge.py --mode model --weights runs/duelist/counter.pt --seeds 9401 9402 --enemy-color 10 --seconds 99 --rounds 2 --repeat 6 --max-steps 60000 --out runs/check-model10
python challenge.py --mode base --weights runs/temporal/selected.pt --seeds 9401 9402 --enemy-color 10 --seconds 99 --rounds 2 --repeat 6 --max-steps 60000 --out runs/check-base10
python challenge.py --mode idle --weights runs/temporal/selected.pt --seeds 9401 9402 --enemy-color 10 --seconds 99 --rounds 2 --repeat 6 --max-steps 60000 --out runs/check-idle10
```

`--rounds 2` 指先取兩勝，遊戲倒數會隨招式暫停。重複平手時依引擎的平手上限規則計分；請分開查看實際回合結果。每批的 `report.json` 保留權重與資產雜湊、每局勝者、時間、血量、回合和覺醒證據，`keys.npy` 是每場的實際按鍵，`engine.log` 含驗證用角色變數。用 `--seat 2` 可換模型座位。若需測 Nanaya，另指定 `--enemy shiki` 或 `--enemy thunder` 和相符的色號。
