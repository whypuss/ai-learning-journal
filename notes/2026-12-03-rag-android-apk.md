# RAG 向量檢索實驗室 Android APK

- **日期**：2026-12-03
- **標籤**：`RAG` `Android` `APK` `WebView` `Cosine`
- **對應實驗**：[labs/02-rag-android-apk/](../labs/02-rag-android-apk/)

## 1. 核心概念
將 RAG 向量檢索流程（文件切片 Chunking → 特徵向量化與 L2 正規化 → 餘弦相似度 Top-K 排序 → Prompt 組裝與回答生成）封裝為離線單頁 Web App，並以輕量原生 Android WebView 外殼打包成獨立 APK，方便在手機上直觀操作與調整參數。

## 2. 關鍵功能
- **問答檢索**：一鍵測試問題，即時顯示 Top-K 命中切片、相似度進度條、`score` 數值與組裝後的 RAG Prompt。
- **知識切片視覺化**：即時調整 `chunk_size` 與 `chunk_overlap`，立刻看到切分出的每個 Chunk 與字元長度。
- **零依賴離線可跑**：內建中英字元 n-gram（1-gram + 2-gram）L2 Normalize 向量引擎，無需網路也能秒出結果；也可在設定頁填入 OpenAI 相容 API 連接真實 LLM。

## 3. 本機重新編譯 APK
```bash
cd labs/02-rag-android-apk
JAVA_HOME=/opt/homebrew/opt/openjdk@17 ANDROID_HOME=~/Library/Android/sdk gradle assembleDebug --no-daemon
```
產出位於 `app/build/outputs/apk/debug/app-debug.apk`。
