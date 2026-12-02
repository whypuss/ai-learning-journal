#!/usr/bin/env python3
"""
完整的 Python + FAISS 向量檢索與 RAG 範例（支援 Android 手機 Termux 實測）

特點：
1. 標準 FAISS 實作：支援 IndexFlatIP（精確餘弦檢索）與 IndexIVFFlat（倒排加速索引），含 save/load 持久化。
2. Android 手機友善：
   - 在 Termux + proot-distro (Ubuntu ARM64) 或電腦環境裝好 faiss-cpu 時，直接呼叫原生 FAISS。
   - 在原生 Termux 未安裝 faiss-cpu 時，自動降級為介面一致的純 NumPy 餘弦檢索，確保立即可跑通。
3. 三種 Embedding 模式（--embedder）：
   - offline : 純 NumPy 中英字元 n-gram 特徵雜湊（零下載，手機秒測）
   - st      : 本地 sentence-transformers 模型（如 BAAI/bge-small-zh-v1.5）
   - api     : OpenAI 相容 /v1/embeddings 介面（可連本機 Ollama 或區網 Mac API）
4. 生成端支援真實 LLM API（環境變數 LLM_API_URL / LLM_API_KEY / LLM_MODEL）或離線抽取式回答。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

try:
    import faiss  # type: ignore

    HAS_FAISS = True
except ImportError:
    faiss = None
    HAS_FAISS = False


# =============================================================================
# 1. 資料結構與文件切片 (Chunking)
# =============================================================================
@dataclass
class DocChunk:
    doc_id: str
    source: str
    chunk_index: int
    text: str


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 120,
    chunk_overlap: int = 25,
) -> List[DocChunk]:
    """
    滑動視窗切片：
    - chunk_size    : 每塊最大字元數（太小語意碎片化，太大稀釋向量語意）
    - chunk_overlap : 相鄰兩塊重疊字元數（避免關鍵句剛好被切斷）
    """
    assert chunk_size > chunk_overlap >= 0, "必須滿足 chunk_size > chunk_overlap >= 0"
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    chunks: List[DocChunk] = []
    step = chunk_size - chunk_overlap
    idx = 0
    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + chunk_size].strip()
        if not piece:
            continue
        chunks.append(
            DocChunk(
                doc_id=f"{source}#{idx}",
                source=source,
                chunk_index=idx,
                text=piece,
            )
        )
        idx += 1
        if start + chunk_size >= len(cleaned):
            break
    return chunks


# =============================================================================
# 2. 多後端 Embedding 模組（離線零依賴 / 本地模型 / OpenAI 相容 API）
# =============================================================================
class BaseEmbedder:
    dim: int

    def encode(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError


class OfflineHashEmbedder(BaseEmbedder):
    """
    純 NumPy 離線中英雙語 1-gram + 2-gram 特徵雜湊向量（專為手機無網路/無模型秒測設計）。
    正式生產建議換成 SentenceTransformerEmbedder 或 OpenAIAPIEmbedder。
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _tokenize(self, text: str) -> List[str]:
        t = text.lower()
        # 抽取英文單詞、數字與中文字元 1-gram / 2-gram
        words = re.findall(r"[a-z0-9]+", t)
        cjk = re.findall(r"[\u4e00-\u9fff]", t)
        bigrams = [cjk[i] + cjk[i + 1] for i in range(len(cjk) - 1)]
        return words + cjk + bigrams

    def encode(self, texts: List[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in self._tokenize(text):
                h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
                idx = h % self.dim
                sign = 1.0 if (h >> 63) == 0 else -1.0
                # 雙字詞與英文詞權重略高於單字，提升中文詞組命中率
                weight = 1.5 if len(tok) >= 2 else 0.8
                vecs[row, idx] += sign * weight
        # L2 正規化，使內積 (Inner Product) 等價於餘弦相似度 (Cosine Similarity)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return (vecs / norms).astype(np.float32)


class SentenceTransformerEmbedder(BaseEmbedder):
    """本地真實語意向量模型（推薦 BAAI/bge-small-zh-v1.5，約 95MB）。"""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        from sentence_transformers import SentenceTransformer  # type: ignore

        self.model = SentenceTransformer(model_name)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: List[str]) -> np.ndarray:
        emb = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(emb, dtype=np.float32)


class OpenAIAPIEmbedder(BaseEmbedder):
    """呼叫 OpenAI 相容 /v1/embeddings（例如 Ollama、Mac 區網 API、雲端 API）。"""

    def __init__(self, api_url: str, api_key: str, model: str):
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dim = 0

    def encode(self, texts: List[str]) -> np.ndarray:
        payload = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.api_url}/embeddings",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        arr = np.array([item["embedding"] for item in data["data"]], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        arr = arr / np.maximum(norms, 1e-12)
        self.dim = arr.shape[1]
        return arr


# =============================================================================
# 3. FAISS 向量索引庫（支援 FlatIP / IVFFlat ＋ Android NumPy 自動降級）
# =============================================================================
class NumpyFlatIPFallback:
    """當 Android 原生 Termux 尚未安裝 faiss-cpu 時的 100% API 相容回退索引。"""

    def __init__(self, dim: int):
        self.d = dim
        self.vectors: Optional[np.ndarray] = None

    @property
    def ntotal(self) -> int:
        return 0 if self.vectors is None else int(self.vectors.shape[0])

    def add(self, x: np.ndarray) -> None:
        x = np.ascontiguousarray(x, dtype=np.float32)
        self.vectors = x if self.vectors is None else np.vstack([self.vectors, x])

    def search(self, q: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        if self.vectors is None or self.ntotal == 0:
            return np.zeros((q.shape[0], k), dtype=np.float32), np.full((q.shape[0], k), -1, dtype=np.int64)
        k = min(k, self.ntotal)
        scores = q @ self.vectors.T  # (nq, ntotal)
        top_idx = np.argsort(-scores, axis=1)[:, :k]
        top_scores = np.take_along_axis(scores, top_idx, axis=1)
        return top_scores.astype(np.float32), top_idx.astype(np.int64)


class FaissVectorStore:
    """
    核心 FAISS 向量庫封裝：
    - index_type="flat": IndexFlatIP（精確掃描，100% 召回率，適合 <10 萬條）
    - index_type="ivf" : IndexIVFFlat（聚類倒排加速，適合數十萬~數百萬條）
      * nlist : 聚類中心（倒排桶）數量，經驗值約 4 * sqrt(N)
      * nprobe: 查詢時掃描的桶數（越大越準、越小越快）
    """

    def __init__(
        self,
        dim: int,
        index_type: str = "flat",
        nlist: int = 8,
        nprobe: int = 4,
    ):
        self.dim = dim
        self.index_type = index_type
        self.nlist = nlist
        self.nprobe = nprobe
        self.chunks: List[DocChunk] = []
        self.using_native_faiss = HAS_FAISS

        if HAS_FAISS:
            if index_type == "flat":
                # Metric = Inner Product；配合 L2 正規化即為餘弦相似度
                self.index = faiss.IndexFlatIP(dim)
            elif index_type == "ivf":
                quantizer = faiss.IndexFlatIP(dim)
                self.index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
                self.index.nprobe = nprobe
            else:
                raise ValueError(f"不支援的 index_type: {index_type}")
        else:
            self.index = NumpyFlatIPFallback(dim)

    @staticmethod
    def _l2_normalize(x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        if HAS_FAISS:
            faiss.normalize_L2(x)
            return x
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.maximum(norms, 1e-12)

    def add_chunks(self, chunks: List[DocChunk], embeddings: np.ndarray) -> None:
        vecs = self._l2_normalize(embeddings.copy())
        if HAS_FAISS and self.index_type == "ivf" and not self.index.is_trained:
            # IVF 索引必須先 train() 找出 nlist 個聚類中心（樣本數需 >= nlist）
            if vecs.shape[0] < self.nlist:
                raise ValueError(f"IVF 訓練樣本數 ({vecs.shape[0]}) 不可小於 nlist ({self.nlist})")
            self.index.train(vecs)
        self.index.add(vecs)
        self.chunks.extend(chunks)

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = 3,
        score_threshold: float = 0.15,
    ) -> List[Tuple[DocChunk, float]]:
        q = self._l2_normalize(query_vec.reshape(1, -1).copy())
        scores, indices = self.index.search(q, min(top_k, max(1, len(self.chunks))))
        results: List[Tuple[DocChunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            if float(score) < score_threshold:
                continue
            results.append((self.chunks[int(idx)], float(score)))
        return results

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        if HAS_FAISS:
            faiss.write_index(self.index, str(folder / "vectors.faiss"))
        else:
            np.save(folder / "vectors.npy", self.index.vectors)
        meta = {
            "dim": self.dim,
            "index_type": self.index_type,
            "nlist": self.nlist,
            "nprobe": self.nprobe,
            "using_native_faiss": self.using_native_faiss,
            "chunks": [asdict(c) for c in self.chunks],
        }
        (folder / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "FaissVectorStore":
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        store = cls(
            dim=meta["dim"],
            index_type=meta["index_type"],
            nlist=meta["nlist"],
            nprobe=meta["nprobe"],
        )
        store.chunks = [DocChunk(**c) for c in meta["chunks"]]
        if HAS_FAISS and (folder / "vectors.faiss").exists():
            store.index = faiss.read_index(str(folder / "vectors.faiss"))
            if store.index_type == "ivf":
                store.index.nprobe = store.nprobe
        elif (folder / "vectors.npy").exists():
            store.index = NumpyFlatIPFallback(store.dim)
            store.index.vectors = np.load(folder / "vectors.npy")
        return store


# =============================================================================
# 4. RAG 檢索增強生成管線 (Retrieve -> Augment -> Generate)
# =============================================================================
class RAGPipeline:
    def __init__(self, embedder: BaseEmbedder, store: FaissVectorStore):
        self.embedder = embedder
        self.store = store

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        score_threshold: float = 0.15,
    ) -> List[Tuple[DocChunk, float]]:
        q_vec = self.embedder.encode([query])[0]
        return self.store.search(q_vec, top_k=top_k, score_threshold=score_threshold)

    @staticmethod
    def build_prompt(query: str, contexts: List[Tuple[DocChunk, float]]) -> str:
        ctx_lines = [
            f"[{i}] (來源: {c.doc_id}, 相似度: {s:.3f})\n{c.text}"
            for i, (c, s) in enumerate(contexts, start=1)
        ]
        ctx_block = "\n\n".join(ctx_lines) if ctx_lines else "（無符合閾值的相關資料）"
        return (
            "你是一個嚴謹的知識庫問答助手。請嚴格根據以下檢索資料回答問題；"
            "若資料中沒有答案，請誠實說明「知識庫中未找到相關資訊」，禁止編造。\n\n"
            f"### 檢索資料\n{ctx_block}\n\n"
            f"### 使用者問題\n{query}\n\n"
            "### 回答（請標註引用編號，如 [1]）"
        )

    def _call_llm_api(self, prompt: str) -> Optional[str]:
        api_url = os.environ.get("LLM_API_URL", "").rstrip("/")
        api_key = os.environ.get("LLM_API_KEY", "ollama")
        model = os.environ.get("LLM_MODEL", "qwen2.5:3b")
        if not api_url:
            return None

        payload = json.dumps(
            {
                "model": model,
                "temperature": 0.2,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{api_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()

    def answer(
        self,
        query: str,
        top_k: int = 3,
        score_threshold: float = 0.15,
    ) -> dict:
        hits = self.retrieve(query, top_k=top_k, score_threshold=score_threshold)
        prompt = self.build_prompt(query, hits)
        llm_reply = self._call_llm_api(prompt)

        if llm_reply is not None:
            mode = "llm-api"
            answer_text = llm_reply
        elif hits:
            mode = "offline-extractive"
            top_chunk, top_score = hits[0]
            answer_text = (
                f"（未設定 LLM_API_URL，以下為離線抽取最相關片段 [1]，相似度 {top_score:.3f}）\n"
                f"{top_chunk.text}"
            )
        else:
            mode = "offline-extractive"
            answer_text = "知識庫中未找到達到相似度閾值的相關資訊。"

        return {
            "query": query,
            "mode": mode,
            "hits": [(c.doc_id, round(s, 4), c.text) for c, s in hits],
            "prompt": prompt,
            "answer": answer_text,
        }


# =============================================================================
# 5. 內建示範知識庫與主程式入口
# =============================================================================
SAMPLE_DOCS = [
    (
        "faiss_guide.md",
        "FAISS 是 Meta AI 開源的高效向量檢索庫，核心支援精確索引 IndexFlatL2 與 IndexFlatIP。"
        "當所有向量經過 L2 正規化後，使用 IndexFlatIP 計算內積即完全等價於餘弦相似度 Cosine Similarity。"
        "當資料量超過十萬級時，可使用 IndexIVFFlat 先將向量聚類到 nlist 個桶中，查詢時僅掃描最近的 nprobe 個桶，大幅降低延遲。",
    ),
    (
        "rag_best_practices.md",
        "RAG 檢索增強生成包含三個步驟：檢索 Retrieve、增強 Augment 與生成 Generate。"
        "切片參數 chunk_size 建議落在 200 到 500 字元之間，chunk_overlap 設為 10% 到 20% 以防上下文被截斷。"
        "檢索階段應設定 score_threshold 過濾低分雜訊，並在 Prompt 中強制要求模型只依據檢索資料回答以降低幻覺。",
    ),
    (
        "android_termux.md",
        "在 Android 手機上測試 Python 與 FAISS，推薦使用 Termux 搭配 proot-distro 安裝 Ubuntu ARM64 環境，"
        "即可透過 pip install faiss-cpu 直接安裝官方 ARM64 wheel，無需在手機端從原始碼編譯 C++。"
        "若僅在原生 Termux 測試，可先安裝 python 與 numpy，並使用離線雜湊向量或連接區網 Ollama API。",
    ),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Python + FAISS 向量檢索與 RAG 完整範例（Android Termux 友善）")
    ap.add_argument("--embedder", choices=["offline", "st", "api"], default="offline", help="向量化引擎")
    ap.add_argument("--index-type", choices=["flat", "ivf"], default="flat", help="FAISS 索引類型")
    ap.add_argument("--top-k", type=int, default=2, help="檢索回傳前 K 筆")
    ap.add_argument("--threshold", type=float, default=0.15, help="最低餘弦相似度閾值")
    ap.add_argument("--save-dir", default="./faiss_rag_index", help="索引儲存目錄")
    ap.add_argument("--interactive", action="store_true", help="進入互動問答模式")
    args = ap.parse_args()

    print(f"[環境狀態] 原生 FAISS: {'已啟用 (faiss-cpu)' if HAS_FAISS else '未安裝（已自動啟用 NumPy 相容模式）'}")

    # 1. 初始化 Embedder
    if args.embedder == "offline":
        embedder: BaseEmbedder = OfflineHashEmbedder(dim=384)
    elif args.embedder == "st":
        embedder = SentenceTransformerEmbedder()
    else:
        embedder = OpenAIAPIEmbedder(
            api_url=os.environ["EMBED_API_URL"],
            api_key=os.environ.get("EMBED_API_KEY", "ollama"),
            model=os.environ.get("EMBED_MODEL", "nomic-embed-text"),
        )

    # 2. 文件切片與向量化
    all_chunks: List[DocChunk] = []
    for src, content in SAMPLE_DOCS:
        all_chunks.extend(chunk_text(content, source=src, chunk_size=110, chunk_overlap=20))
    vectors = embedder.encode([c.text for c in all_chunks])

    # 3. 建置索引並驗證 save / load 持久化
    nlist = min(4, len(all_chunks))
    store = FaissVectorStore(dim=vectors.shape[1], index_type=args.index_type, nlist=nlist, nprobe=2)
    store.add_chunks(all_chunks, vectors)

    save_dir = Path(args.save_dir)
    store.save(save_dir)
    reloaded = FaissVectorStore.load(save_dir)
    rag = RAGPipeline(embedder=embedder, store=reloaded)
    print(f"[索引完成] 共 {len(reloaded.chunks)} 個切片，維度 d={reloaded.dim}，已持久化至 {save_dir}\n")

    # 4. 預設示範查詢
    demo_queries = [
        "FAISS 怎麼計算餘弦相似度？nlist 和 nprobe 是什麼？",
        "Android 手機 Termux 怎麼安裝測試 FAISS？",
        "RAG 的 chunk_size 和 chunk_overlap 建議怎麼設？",
    ]
    for q in demo_queries:
        res = rag.answer(q, top_k=args.top_k, score_threshold=args.threshold)
        print("=" * 68)
        print(f"問題：{res['query']}")
        print(f"命中切片（Top-{args.top_k}）：")
        for doc_id, score, txt in res["hits"]:
            print(f"  - [{doc_id}] score={score:.4f} | {txt[:58]}...")
        print(f"回答 ({res['mode']})：\n{res['answer']}\n")

    # 5. 可選互動模式（手機終端直接輸入提問）
    if args.interactive:
        print("進入互動模式（輸入 exit 離開）：")
        while True:
            try:
                user_q = input("\n你問 > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_q or user_q.lower() in ("exit", "quit", "q"):
                break
            res = rag.answer(user_q, top_k=args.top_k, score_threshold=args.threshold)
            print(res["answer"])


if __name__ == "__main__":
    main()
