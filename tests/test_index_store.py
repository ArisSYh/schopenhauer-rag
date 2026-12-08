import sys, tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from schopenhauer_rag.corpus import Chunk
from schopenhauer_rag.index_store import load_or_build

class FakeModel:
 def __init__(self): self.calls=0
 def encode(self,texts,**kwargs):
  self.calls+=1
  x=np.ones((len(texts),4),dtype=np.float32)
  return x/np.linalg.norm(x,axis=1,keepdims=True)

def main():
 c=[Chunk('a.txt','a:1','text','01',paragraph_id=1,start_char=0,end_char=4)]; m=FakeModel()
 with tempfile.TemporaryDirectory() as d:
  p=Path(d)/'index.npz'
  _,status=load_or_build(p,c,m,'test',max_chars=520,overlap=90); assert status=='rebuilt'
  _,status=load_or_build(p,c,m,'test',max_chars=520,overlap=90); assert status=='cache' and m.calls==1
  _,status=load_or_build(p,c,m,'test',max_chars=400,overlap=90); assert status=='rebuilt' and m.calls==2
  _,status=load_or_build(p,c,m,'test',model_revision='rev2',max_chars=400,overlap=90); assert status=='rebuilt' and m.calls==3
  p.write_bytes(b'broken archive')
  _,status=load_or_build(p,c,m,'test',model_revision='rev2',max_chars=400,overlap=90); assert status=='rebuilt' and m.calls==4
 print('index store checks passed')
if __name__=='__main__': main()
