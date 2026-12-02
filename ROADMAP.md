# AI 學習路線圖 (Roadmap)

記錄從基礎概念到系統實作的學習階段與完成狀態。

## 階段一：基礎與工程環境
- [x] Python 環境與向量運算基礎（NumPy 矩陣、餘弦相似度、L2 距離）
- [ ] Embedding 原理：詞向量、句向量與語意空間對齊
- [ ] Tokenizer 與 Token 計算（BPE、中英文分詞差異）

## 階段二：RAG 與知識庫檢索
- [x] 文件切片策略（Chunking：Fixed Window vs Overlap）
- [x] FAISS 索引機制（`IndexFlatIP` 精確檢索 vs `IndexIVFFlat` 倒排加速）
- [ ] 混合檢索（BM25 關鍵字 + Vector 語意 + RRF 融合排序）
- [ ] Rerank 重排模型與檢索評估指標（Recall@K, MRR）

## 階段三：LLM 原理與應用開發
- [ ] Transformer 架構（Self-Attention、KV Cache、Positional Encoding）
- [ ] Prompt Engineering 與結構化輸出（JSON Schema / Function Calling）
- [ ] Agent 工作流（ReAct、Tool Use、Memory 記憶機制）

## 階段四：模型微調與本地部署
- [ ] LoRA / QLoRA 參數高效微調原理
- [ ] 本地推論與量化（GGUF / MLX / Ollama）
- [ ] 推論效能評估（TTFT、TPS、記憶體佔用）
