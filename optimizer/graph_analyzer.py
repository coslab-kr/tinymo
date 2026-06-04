import tensorflow as tf
import numpy as np

from tensorflow.lite.python.schema_py_generated import *

class Target:
  def __init__(self):
    self.id = None
    self.type = None
    self.info = None

class ColdRangeInfo:
  def __init__(self, size):
    self.start = None
    self.end = None
    self.size = size

  def __len__(self):
    if self.start == None or self.end == None:
      return 0
    return (self.end - self.start) + 1

class SeparableConvInfo:
  def __init__(self, pw_op, dw_op):
    self.pw_op = pw_op
    self.dw_op = dw_op

class GraphAnalyzer:
  def __init__(self):
    self.simulators = {
      "SPILL": self.simulate_tensor_spilling,
      "SPLIT": self.simulate_tensor_splitting
    }
 
  def analyze(self, model, plan):

    target = Target()
    max_benefit = 0

    for tp in self.simulators:
      tensor, info, benefit = self.simulators[tp](model, plan)
      if benefit > max_benefit:
        target.id = tensor
        target.type = tp
        target.info = info
    
    return target
  
  def simulate_tensor_spilling(self, model, plan):
    graph = model.subgraphs[0]
    
    footprint = plan.memory_footprint()
    peak_pos = np.argmax(footprint)
    
    segments = plan.segments[peak_pos]
    cold_range = dict([(seg.tensor_id, ColdRangeInfo(seg.high - seg.low)) 
                       for seg in segments])

    for t, operator in enumerate(graph.operators[:peak_pos]):
      for tensor_id in operator.outputs + operator.inputs:
        if tensor_id in cold_range:
          cold_range[tensor_id].start = t

    for t, operator in enumerate(graph.operators[peak_pos:]):
      for tensor_id in operator.inputs:
        if tensor_id in cold_range and not cold_range[tensor_id].end:
          cold_range[tensor_id].end = peak_pos + t

    tensor = None
    info = None
    benefit = 0

    max_length = 0
    for tensor_id in cold_range:
      if len(cold_range[tensor_id]) > max_length:
        tensor = tensor_id
        info = cold_range[tensor_id]
        benefit = info.size

    if max_length < 5:
      return None, None, 0.0

    return tensor, info, benefit

  def simulate_tensor_splitting(self, model, plan):
    graph = model.subgraphs[0]
 
    footprint = plan.memory_footprint()
    peak_pos = np.argmax(footprint)

    peak_op = graph.operators[peak_pos]
    peak_opcode = model.operatorCodes[peak_op.opcodeIndex]

    if peak_opcode.deprecatedBuiltinCode == BuiltinOperator.DEPTHWISE_CONV_2D:
      peak_pos = peak_pos - 1
      peak_op = graph.operators[peak_pos]
      peak_opcode = model.operatorCodes[peak_op.opcodeIndex]

    if peak_opcode.deprecatedBuiltinCode != BuiltinOperator.CONV_2D:
      return None, None, 0
 
    def find_next_user(tensor): 
      for i, op in enumerate(graph.operators[peak_pos:]):
        if tensor in op.inputs:
          return peak_pos + i
      return -1

    next_pos = find_next_user(peak_op.outputs[0])
    next_op = graph.operators[next_pos] 
    next_opcode = model.operatorCodes[next_op.opcodeIndex]
    if next_opcode.deprecatedBuiltinCode != BuiltinOperator.DEPTHWISE_CONV_2D:
      return None, None, 0

    peak_tensor = graph.tensors[peak_op.outputs[0]]
    next_tensor = graph.tensors[next_op.outputs[0]]

    peak_tensor_size = np.prod(peak_tensor.shape)
    next_tensor_size = np.prod(next_tensor.shape)

    if peak_tensor_size < next_tensor_size:
      return None, None, 0

    tensor = peak_op.outputs[0]
    info = SeparableConvInfo(peak_pos, next_pos)
    benefit = (peak_tensor_size - next_tensor_size) / 2

    return tensor, info, benefit
