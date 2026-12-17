import random
from .model import Gate,LogicModel
def fit(dataset,seed=42,validation_fraction=.25):
 rng=random.Random(seed);ss=dataset["samples"];order=list(range(len(ss)));rng.shuffle(order)
 nv=max(1,min(len(ss)-1,round(len(ss)*validation_fraction))) if len(ss)>1 and validation_fraction else 0
 vi=set(order[:nv]);tr=[s for i,s in enumerate(ss) if i not in vi] or ss;va=[s for i,s in enumerate(ss) if i in vi]
 gates=[];outs=[]
 for oi in range(dataset["output_width"]):
  best=None
  for tt in range(256):
   def err(rows):
    total=0
    for x,y in rows:
     a=x[0];b=x[1] if len(x)>1 else 0;c=x[2] if len(x)>2 else 0
     total+=(((tt>>(a|(b<<1)|(c<<2)))&1)!=y[oi])
    return total
   score=(err(tr),err(va),tt)
   if best is None or score<best:best=score
  gates.append(Gate(best[2],(0,1 if dataset["input_width"]>1 else 0,2 if dataset["input_width"]>2 else 0)));outs.append(dataset["input_width"]+len(gates)-1)
 m=LogicModel(dataset["input_width"],gates,outs);m.validate()
 def metrics(rows):
  if not rows:return {"loss":0.0,"accuracy":1.0}
  wrong=sum(m.evaluate(x)!=list(y) for x,y in rows);return {"loss":wrong/len(rows),"accuracy":1-wrong/len(rows)}
 return m,[{"epoch":1,"train":metrics(tr),"validation":metrics(va),"gates":len(gates),"parameters":len(gates)*9}]
