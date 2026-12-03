"""Versioned, atomic local persistence for chunk embeddings."""
from __future__ import annotations
import hashlib
import json
import os
import tempfile
import fcntl
from pathlib import Path
import numpy as np
from .corpus import Chunk

INDEX_VERSION = 3

def fingerprint(chunks: list[Chunk], model_name: str, *, max_chars: int = 520, overlap: int = 90, model_revision: str = "") -> str:
    h=hashlib.sha256(json.dumps({"model":model_name,"revision":model_revision,"max_chars":max_chars,"overlap":overlap,"version":INDEX_VERSION},sort_keys=True).encode())
    for c in chunks:
        # index_text (not text) is what gets embedded; heading-prefix changes
        # must invalidate the cache just like body edits.
        h.update(c.source.encode()); h.update(c.chunk_id.encode()); h.update(c.index_text.encode()); h.update(c.document_version.encode()); h.update(json.dumps(c.access_groups).encode())
    return h.hexdigest()

def load_or_build(path: Path, chunks: list[Chunk], model, model_name: str, *, max_chars: int = 520, overlap: int = 90, model_revision: str = ""):
    key=fingerprint(chunks,model_name,max_chars=max_chars,overlap=overlap,model_revision=model_revision)
    path.parent.mkdir(parents=True,exist_ok=True)
    lock_path=path.with_suffix(path.suffix+".lock")
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        return _load_or_build_locked(path,chunks,model,model_name,key,max_chars,overlap,model_revision)

def _load_or_build_locked(path: Path, chunks: list[Chunk], model, model_name: str, key: str, max_chars: int, overlap: int, model_revision: str):
    if path.exists():
        try:
            with np.load(path,allow_pickle=False) as data:
                meta=json.loads(str(data["metadata"].item()))
                vectors=data["vectors"]
                if (meta.get("version")==INDEX_VERSION and meta.get("fingerprint")==key and
                    vectors.ndim==2 and vectors.shape[0]==len(chunks) and vectors.shape[1]>0 and
                    np.isfinite(vectors).all() and np.allclose(np.linalg.norm(vectors,axis=1),1.0,atol=1e-3)):
                    return vectors, "cache"
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass
    vectors=model.encode([c.index_text for c in chunks],normalize_embeddings=True,show_progress_bar=False)
    vectors=np.asarray(vectors,dtype=np.float32)
    if vectors.ndim!=2 or vectors.shape[0]!=len(chunks) or not np.isfinite(vectors).all():
        raise ValueError("embedding 模型返回了无效向量矩阵")
    fd,temp_name=tempfile.mkstemp(prefix=path.name+".",suffix=".tmp",dir=str(path.parent))
    try:
        with os.fdopen(fd,"wb") as f:
            np.savez_compressed(f,metadata=json.dumps({"version":INDEX_VERSION,"fingerprint":key,"model":model_name,"revision":model_revision,"max_chars":max_chars,"overlap":overlap}),vectors=vectors)
            f.flush(); os.fsync(f.fileno())
        os.replace(temp_name,path)
    finally:
        if os.path.exists(temp_name): os.unlink(temp_name)
    return np.asarray(vectors,dtype=np.float32), "rebuilt"
