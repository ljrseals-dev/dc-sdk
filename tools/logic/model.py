from dataclasses import dataclass
@dataclass(frozen=True)
class Gate:
    truth_table:int
    inputs:tuple
@dataclass
class LogicModel:
    input_count:int
    gates:list
    outputs:list
    def validate(self):
        if not 1<=self.input_count<=3 or not self.outputs: raise ValueError("models require 1..3 inputs and outputs")
        for i,g in enumerate(self.gates):
            if not 0<=g.truth_table<=255 or len(g.inputs)!=3: raise ValueError("invalid LUT3 gate")
            if any(type(r)is not int or r<0 or r>=self.input_count+i for r in g.inputs): raise ValueError("invalid gate reference")
        if any(type(r)is not int or r<0 or r>=self.input_count+len(self.gates) for r in self.outputs): raise ValueError("invalid output reference")
    def evaluate(self,inputs):
        self.validate()
        if len(inputs)!=self.input_count or any(v not in (0,1) for v in inputs): raise ValueError("invalid input vector")
        values=list(inputs)
        for g in self.gates:
            a,b,c=(values[r] for r in g.inputs)
            idx=a|(b<<1)|(c<<2);values.append((g.truth_table>>idx)&1)
        return [values[r] for r in self.outputs]
