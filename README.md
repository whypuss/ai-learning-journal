# AI Learning Journal 🚀

個人 AI 學習與實戰記錄倉庫：整理核心概念筆記、可執行的最小實驗程式碼（Labs）、踩坑紀錄與學習路線圖。

## 📚 目錄結構

```text
ai-learning-journal/
├── README.md                  # 學習總覽與最新筆記索引
├── ROADMAP.md                 # AI 學習路線圖與進度追蹤
├── notes/                     # 每日／專題學習筆記（Markdown）
├── labs/                      # 可獨立運行的實戰程式碼範例
├── templates/                 # 標準筆記模板
│   └── daily-note.md
└── scripts/                   # 輔助工具（自動開新筆記並更新索引）
    └── new_note.py
```

## 📝 學習筆記索引

<!-- NOTES_INDEX_START -->
| 日期 | 主題 | 關鍵標籤 | 筆記連結 | 對應實驗 |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-02 | FAISS 向量檢索與 RAG 基礎實作 | `RAG` `FAISS` `Embedding` `Cosine` | [2026-12-02-faiss-rag.md](notes/2026-12-02-faiss-rag.md) | [01-faiss-rag](labs/01-faiss-rag/rag_faiss_demo.py) |
| 2026-12-03 | RAG 向量檢索實驗室 Android APK | `RAG` `Android` `APK` `WebView` | [2026-12-03-rag-android-apk.md](notes/2026-12-03-rag-android-apk.md) | [02-rag-android-apk](labs/02-rag-android-apk/) |
<!-- NOTES_INDEX_END -->

## ⚡ 快速新增一筆學習記錄

```bash
# 建立新筆記並自動加入 README 索引
python3 scripts/new_note.py "Transformer Self-Attention 原理" --tags "LLM,Attention"
```

執行後會在 `notes/` 生成對應日期的 Markdown 筆記，並自動更新本頁的索引表格。
