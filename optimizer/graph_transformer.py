import tensorflow as tf
import numpy as np
import copy

from tensorflow.lite.python.schema_py_generated import *

def make_builtin_opcode(model, builtin_code):
  for opcode_id, opcode in enumerate(model.operatorCodes):
    if opcode.builtinCode == builtin_code:
      return opcode_id
  opcode = OperatorCodeT()
  opcode.builtinCode = builtin_code
  model.operatorCodes.append(opcode)
  return len(model.operatorCodes) - 1

def make_custom_opcode(model, custom_code):
  for opcode_id, opcode in enumerate(model.operatorCodes):
    if opcode.customCode == custom_code:
      return opcode_id
  opcode = OperatorCodeT()
  opcode.customCode = custom_code
  opcode.builtinCode = BuiltinOperator.CUSTOM
  model.operatorCodes.append(opcode)
  return len(model.operatorCodes) - 1

def decode_tensor_name(tensor):
  if isinstance(tensor.name, bytes):
    return tensor.name.decode('utf-8')
  return tensor.name

class GraphTransformer:
  @staticmethod
  def replace_tensor(operators, tensor_id, new_tensor_id):
    for operator in operators:
      if not tensor_id in operator.inputs:
        continue
      pos = list(operator.inputs).index(tensor_id)
      operator.inputs[pos] = new_tensor_id
    return

  @staticmethod
  def make_split_operator(model, victim_id, split_size):
    graph = model.subgraphs[0]
    victim = graph.tensors[victim_id]

    size_splits = [victim.shape[-1] - split_size, split_size]
    axis = 3 # split along the channel axis

    size_splits_buffer = BufferT()
    size_splits_buffer.data = size_splits
    model.buffers.append(size_splits_buffer)

    size_splits_tensor = TensorT()
    size_splits_tensor.shape = [2]
    size_splits_tensor.type = TensorType.INT32
    size_splits_tensor.buffer = len(model.buffers) - 1
    size_splits_tensor.name = "SplitV/size_splits"

    axis_buffer = BufferT()
    axis_buffer.data = [axis]
    model.buffers.append(axis_buffer)

    axis_tensor = TensorT()
    axis_tensor.shape = [1]
    axis_tensor.type = TensorType.INT32
    axis_tensor.buffer = len(model.buffers) - 1
    axis_tensor.name = "SplitV/axis"

    graph.tensors += [size_splits_tensor, axis_tensor]
    size_splits_tensor_id = len(graph.tensors) - 2
    axis_tensor_id = len(graph.tensors) - 1

    output_tensors = [copy.deepcopy(victim), copy.deepcopy(victim)]
    output_tensors[0].name = decode_tensor_name(victim) + "/SplitV/tensor1"
    output_tensors[1].name = decode_tensor_name(victim) + "/SplitV/tensor2"
    output_tensors[0].shape[axis] = size_splits[0]
    output_tensors[1].shape[axis] = size_splits[1]

    graph.tensors += output_tensors
    output_tensor1_id = len(graph.tensors) - 2
    output_tensor2_id = len(graph.tensors) - 1

    option = SplitVOptionsT()
    option.numSplits = 2

    operator = OperatorT()
    operator.opcodeIndex = make_builtin_opcode(model, BuiltinOperator.SPLIT_V)
    operator.inputs = [victim_id, size_splits_tensor_id, axis_tensor_id]
    operator.outputs = [output_tensor1_id, output_tensor2_id]
    operator.builtinOptions = option

    return operator

  @staticmethod
  def make_concat_operator(model, victim_id, input_ids):
    graph = model.subgraphs[0]
    victim = graph.tensors[victim_id]

    output_tensor = copy.deepcopy(victim)
    output_tensor.name = decode_tensor_name(victim) + "/Fetching"

    graph.tensors.append(output_tensor)
    output_tensor_id = len(graph.tensors) - 1

    option = ConcatenationOptionsT()
    option.axis = 3

    operator = OperatorT()
    operator.opcodeIndex = make_builtin_opcode(model, BuiltinOperator.CONCATENATION)
    operator.inputs = [input_id for input_id in input_ids]
    operator.outputs = [output_tensor_id]
    operator.builtinOptions = option

    return operator

  """
  def insert_split_operator(self, model, victim_id, split_size, ops_id, ope_id):
    graph = model.subgraphs[0]
    victim = graph.tensors[victim_id]

    if victim.shape[-1] == split_size:
      return victim, ops_id, ope_id

    split_operator = self.make_split_operator(model, victim_id, split_size)
    graph.operators.insert(ops_id+1, split_operator)

    concat_operator = self.make_concat_operator(model, victim_id, split_operator.outputs)
    graph.operators.insert(ope_id+1, concat_operator)

    concat_output_id = concat_operator.outputs[0]
    self.replace_tensor(graph.operators[ope_id+2:], victim_id, concat_output_id)

    victim_id = split_operator.outputs[1]
    return victim_id, ops_id+1, ope_id+1
  """

  @staticmethod
  def make_spill_operator(model, victim_id):
    operator = OperatorT()
    operator.opcodeIndex = make_custom_opcode(model, "Spill")
    operator.inputs = [victim_id]
    operator.outputs = []
    operator.customOptions = [victim_id]
    return operator

  @staticmethod
  def make_fetch_operator(model, fetch_id, output_id):
    operator = OperatorT()
    operator.opcodeIndex = make_custom_opcode(model, "Fetching")
    operator.inputs = []
    operator.outputs = [output_id]
    operator.customOptions = [3, 0, fetch_id]
    return operator

  def spill_tensor(self, model, info):
    graph = model.subgraphs[0]
    victim = graph.tensors[victim_id]

    spill_operator = self.make_spill_operator(model, victim_id)
    graph.operators.insert(ops_id+1, spill_operator)

    output_tensor = copy.deepcopy(victim)
    output_tensor.name = decode_tensor_name(victim) + "/Fetching"
    graph.tensors.append(output_tensor)

    output_tensor_id = len(graph.tensors) - 1
    self.replace_tensor(graph.operators[ope_id+1:], victim_id, output_tensor_id)

    fetch_operator = self.make_fetch_operator(model, victim_id, output_tensor_id)
    graph.operators.insert(ope_id+1, fetch_operator)

    while self.fuse_operators(model, ope_id + 1):
      continue

    return

  @staticmethod
  def find_users(operators, tensor_id):
    users = []
    for operator in operators:
      if tensor_id in operator.inputs:
        users.append(operator)
    return users

  @staticmethod
  def merge_concat_operator(first, second, interim_id):
    inputs = [input_id for input_id in second.inputs]
    pos = inputs.index(interim_id)

    first.inputs = inputs[:pos] + first.inputs + inputs[pos+1:]
    first.customOptions[1::2] = [k + pos for k in first.customOptions[1::2]]
    first.outputs = [output_id for output_id in second.outputs]
    return

  @staticmethod
  def merge_fetch_option(first, second, pos):
    first_option = first.customOptions
    second_option = second.customOptions

    if second_option is None:
      return first_option

    offset = len(first.inputs)

    index_list = [k + pos for k in first_option[1::2]]
    index_list += [k + offset if k > pos else k for k in second_option[1::2]]
    id_list = first_option[2::2] + second_option[2::2]

    fetch_list = sorted(zip(index_list, id_list))
    return first_option[0] + [val for tup in fetch_list for val in tup]

  @staticmethod
  def merge_fetch_operator(first, second, interim_id):
    inputs = [input_id for input_id in second.inputs]
    pos = second.inputs.index(interim_id)

    first.customOptions = self.merge_fetch_option(first, second, pos)
    first.inputs = inputs[:pos] + first.inputs + inputs[pos+1:]
    first.outputs = [output_id for output_id in second.outputs]
    return

  def make_fused_conv_operator(self, model, first, second, interim_id):
    inputs = [input_id for input_id in second.inputs]
    pos = inputs.index(interim_id)

    first.opcodeIndex = make_custom_opcode(model, "FusedConv2D")

    conv2DOptions = [
      second.builtinOptions.padding,
      second.builtinOptions.strideW,
      second.builtinOptions.strideH,
      second.builtinOptions.fusedActivationFunction,
      second.builtinOptions.dilationWFactor,
      second.builtinOptions.dilationHFactor,
    ]

    first.customOptions = conv2DOptions + self.merge_fetch_option(first, second, pos)
    first.inputs = inputs[:pos] + first.inputs + inputs[pos+1:]
    first.outputs = [output_id for output_id in second.outputs]
    return

  def merge_fused_conv_operator(self, model, first, second, interim_id):
    inputs = [input_id for input_id in second.inputs]
    pos = inputs.index(interim_id)

    first.opcodeIndex = make_custom_opcode(model, "FusedConv2D")

    conv2DOptions = second.customOptions[:6]
    second.customOptions = second.customOptions[6:]

    first.customOptions = conv2DOptions + self.merge_fetch_option(first, second, pos)
    first.inputs = inputs[:pos] + first.inputs + inputs[pos+1:]
    first.outputs = [output_id for output_id in second.outputs]
    return

  def fuse_operators(self, model, op_id):
    graph = model.subgraphs[0]

    first = graph.operators[op_id]
    first_opcode = model.operatorCodes[first.opcodeIndex]

    if first_opcode.builtinCode != BuiltinOperator.CUSTOM:
      return False
    if first_opcode.customCode != "Fetching":
      return False

    def num_elem(tensor_ids):
      tensors = [graph.tensors[i] for i in tensor_ids]
      return sum([np.prod(t.shape) for t in tensors])

    interim_id = first.outputs[0]
    users = self.find_users(graph.operators, interim_id)
    if len(users) != 1:
      return False

    second = users[0]
    second_opcode = model.operatorCodes[second.opcodeIndex]

    threshold = min(num_elem(first.inputs), num_elem(second.outputs))
    if num_elem([interim_id]) < threshold:
      return False

    if second_opcode.builtinCode == BuiltinOperator.CONCATENATION:
      self.merge_concat_operator(first, second, interim_id)
      graph.operators.remove(second)
      return True
    if second_opcode.builtinCode == BuiltinOperator.CONV_2D:
      self.make_fused_conv_operator(model, first, second, interim_id)
      graph.operators.remove(second)
      return True
    if second_opcode.builtinCode == BuiltinOperator.CUSTOM:
      if second_opcode.customCode == "Fetching":
        self.merge_fetch_operator(first, second, interim_id)
        graph.operators.erase(second)
        return True
      elif second_opcode.customCode == "FusedConv2D":
        self.merge_fused_conv_operator(model, first, second, interim_id)
        graph.operators.erase(second)
        return True

    return False

  def split_tensor(self, model, info):
    def split_quantization_parameter(tensor1, tensor2, index):
      quant_param = copy.copy(tensor1.quantization)
      tensor2.quantization = copy.copy(quant_param)

      if quant_param.min is not None:
        tensor1.quantization.min = quant_param.min[:index]
        tensor2.quantization.min = quant_param.min[index:]
      if quant_param.max is not None:
        tensor1.quantization.max = quant_param.max[:index]
        tensor2.quantization.max = quant_param.max[index:]
      tensor1.quantization.scale = quant_param.scale[:index]
      tensor2.quantization.scale = quant_param.scale[index:]
      tensor1.quantization.zeroPoint = quant_param.zeroPoint[:index]
      tensor2.quantization.zeroPoint = quant_param.zeroPoint[index:]
      return

    graph = model.subgraphs[0]

    pw_op1 = graph.operators[info.pw_op]
    dw_op1 = graph.operators[info.dw_op]

    ## Split the pointwise convolution

    # Split the convolution filters
    pw_kernel1 = graph.tensors[pw_op1.inputs[1]]
    pw_kernel_shape = pw_kernel1.shape.copy()

    pw_kernel_data = model.buffers[pw_kernel1.buffer].data.copy()
    pw_kernel1.shape[0] //= 2

    pw_kernel_size = np.prod(pw_kernel_shape)
    model.buffers[pw_kernel1.buffer].data = pw_kernel_data[:pw_kernel_size//2].copy()

    pw_kernel2_buffer = BufferT()
    pw_kernel2_buffer.data = pw_kernel_data[pw_kernel_size//2:].copy()
    model.buffers.append(pw_kernel2_buffer)

    pw_kernel2 = TensorT()
    pw_kernel2.shape = pw_kernel_shape.copy()
    pw_kernel2.shape[0] = pw_kernel_shape[0] - pw_kernel1.shape[0]
    pw_kernel2.type = pw_kernel1.type
    pw_kernel2.buffer = len(model.buffers)-1
    pw_kernel2.name = decode_tensor_name(pw_kernel1) + "/Buddy"

    split_quantization_parameter(pw_kernel1, pw_kernel2, pw_kernel1.shape[0])
    
    graph.tensors.append(pw_kernel2)
    pw_kernel2_id = len(graph.tensors)-1

    # Split the convolution biases
    # TODO: Get the size of the element type
    pw_bias1 = graph.tensors[pw_op1.inputs[2]]
    pw_bias_shape = pw_bias1.shape.copy()
    pw_bias_data = model.buffers[pw_bias1.buffer].data.copy()

    pw_bias1_buffer = BufferT()
    pw_bias1_buffer.data = pw_bias_data[:pw_bias_shape[0]//2*4].copy()
    
    model.buffers.append(pw_bias1_buffer)
    pw_bias1_buffer_id = len(model.buffers)-1 

    pw_bias1_new = TensorT()
    pw_bias1_new.shape = pw_bias_shape.copy()
    pw_bias1_new.shape[0] = pw_bias_shape[0] //2
    pw_bias1_new.type = pw_bias1.type
    pw_bias1_new.buffer = pw_bias1_buffer_id
    pw_bias1_new.name = decode_tensor_name(pw_bias1) + "/Copy"
    pw_bias1_new.quantization = copy.deepcopy(pw_bias1.quantization)

    graph.tensors.append(pw_bias1_new)
    pw_bias1_new_id = len(graph.tensors)-1
    if pw_op1.inputs[2] == dw_op1.inputs[2]:
      dw_op1.inputs[2] = pw_bias1_new_id 
    pw_op1.inputs[2] = pw_bias1_new_id

    pw_bias2_buffer = BufferT()
    pw_bias2_buffer.data = pw_bias_data[pw_bias_shape[0]//2*4:].copy()
    
    model.buffers.append(pw_bias2_buffer)
    pw_bias2_buffer_id = len(model.buffers)-1 

    pw_bias2 = TensorT()
    pw_bias2.shape = pw_bias_shape.copy()
    pw_bias2.shape[0] = pw_bias_shape[0] - pw_bias1_new.shape[0]
    pw_bias2.type = pw_bias1.type
    pw_bias2.buffer = pw_bias2_buffer_id
    pw_bias2.name = decode_tensor_name(pw_bias1_new) + "/Buddy"

    split_quantization_parameter(pw_bias1_new, pw_bias2, pw_bias1_new.shape[0])

    graph.tensors.append(pw_bias2)
    pw_bias2_id = len(graph.tensors)-1

    # Split the output of the conovlution
    pw_output1 = graph.tensors[pw_op1.outputs[0]]
    pw_output_shape = pw_output1.shape.copy()
    pw_output1.shape[3] //= 2

    pw_output2 = TensorT()
    pw_output2.shape = pw_output_shape.copy()
    pw_output2.shape[3] = pw_output_shape[3] - pw_output1.shape[3]
    pw_output2.type = pw_output1.type
    pw_output2.quantization = copy.copy(pw_output1.quantization)

    graph.tensors.append(pw_output2)
    pw_output2_id = len(graph.tensors)-1

    pw_op2 = copy.deepcopy(pw_op1)
    pw_op2.inputs = [pw_op1.inputs[0], pw_kernel2_id, pw_bias2_id]
    pw_op2.outputs = [pw_output2_id]
    graph.operators.insert(info.dw_op+1, pw_op2)

    ## Split the depthwise convolution

    # Split the convolution filters
    dw_kernel1 = graph.tensors[dw_op1.inputs[1]]
    dw_kernel_shape = dw_kernel1.shape.copy()

    dw_kernel_data = model.buffers[dw_kernel1.buffer].data.copy()
    dw_kernel1.shape[3] //= 2

    # Split the convolution filters
    dw_kernel1_data = dw_kernel_data.copy().reshape(dw_kernel_shape)
    dw_kernel1_data = dw_kernel1_data[:,:,:,:dw_kernel_shape[3]//2]
    model.buffers[dw_kernel1.buffer].data = dw_kernel1_data.flatten()

    dw_kernel2_data = dw_kernel_data.copy().reshape(dw_kernel_shape)
    dw_kernel2_data = dw_kernel2_data[:,:,:,dw_kernel_shape[3]//2:]

    dw_kernel2_buffer = BufferT()
    dw_kernel2_buffer.data = dw_kernel2_data.flatten()
    model.buffers.append(dw_kernel2_buffer)

    dw_kernel2 = TensorT()
    dw_kernel2.shape = dw_kernel_shape.copy()
    dw_kernel2.shape[3] = dw_kernel_shape[3] - dw_kernel1.shape[3]
    dw_kernel2.type = dw_kernel1.type
    dw_kernel2.buffer = len(model.buffers)-1
    dw_kernel2.name = decode_tensor_name(dw_kernel1) + "/Buddy"

    split_quantization_parameter(dw_kernel1, dw_kernel2, dw_kernel1.shape[3])

    graph.tensors.append(dw_kernel2)
    dw_kernel2_id = len(graph.tensors)-1

    # Split the convolution bias
    if pw_op1.inputs[2] != dw_op1.inputs[2]:
      dw_bias1 = graph.tensors[dw_op1.inputs[2]]
      dw_bias_shape = dw_bias1.shape.copy()
      dw_bias_data = model.buffers[dw_bias1.buffer].data.copy()

      dw_bias1_buffer = BufferT()
      dw_bias1_buffer.data = dw_bias_data[:dw_bias_shape[0]//2*4].copy()

      model.buffers.append(dw_bias1_buffer)
      dw_bias1_buffer_id = len(model.buffers)-1 

      dw_bias1_new = TensorT()
      dw_bias1_new.shape = dw_bias_shape.copy()
      dw_bias1_new.shape[0] = dw_bias_shape[0]//2
      dw_bias1_new.type = dw_bias1.type
      dw_bias1_new.buffer = dw_bias1_buffer_id
      dw_bias1_new.name = decode_tensor_name(dw_bias1) + "/Copy"
      dw_bias1_new.quantization = copy.deepcopy(dw_bias1.quantization)

      graph.tensors.append(dw_bias1_new)
      dw_bias1_new_id = len(graph.tensors)-1
      dw_op1.inputs[2] = dw_bias1_new_id

      dw_bias2_buffer = BufferT()
      dw_bias2_buffer.data = dw_bias_data[dw_bias_shape[0]//2*4:].copy()
      model.buffers.append(dw_bias2_buffer)
      dw_bias2_buffer_id = len(model.buffers)-1 

      dw_bias2 = TensorT()
      dw_bias2.shape = dw_bias_shape.copy()
      dw_bias2.shape[0] = dw_bias_shape[0] - dw_bias1_new.shape[0]
      dw_bias2.type = dw_bias1.type
      dw_bias2.buffer = dw_bias2_buffer_id
      dw_bias2.name = decode_tensor_name(dw_bias1) + "/Buddy"

      split_quantization_parameter(dw_bias1_new, dw_bias2, dw_bias1_new.shape[0])

      graph.tensors.append(dw_bias2)
      dw_bias2_id = len(graph.tensors)-1
    else:
      dw_bias2_id = pw_bias2_id

    # Split the convolution output
    dw_output1 = graph.tensors[dw_op1.outputs[0]]
    dw_output_shape = dw_output1.shape.copy()
    dw_output1.shape[3] //= 2

    dw_output2 = TensorT()
    dw_output2.shape = dw_output_shape.copy()
    dw_output2.shape[3] = dw_output_shape[3] - dw_output1.shape[3]
    dw_output2.type = dw_output1.type
    dw_output2.quantization = copy.copy(dw_output1.quantization)

    graph.tensors.append(dw_output2)
    dw_output2_id = len(graph.tensors)-1

    dw_op2 = copy.deepcopy(dw_op1)
    dw_op2.inputs = [pw_op2.outputs[0], dw_kernel2_id, dw_bias2_id]
    dw_op2.outputs = [dw_output2_id]
    graph.operators.insert(info.dw_op+2, dw_op2)

    concat_output = TensorT()
    concat_output.shape = dw_output1.shape.copy()
    concat_output.shape[3] *= 2
    concat_output.type = dw_output1.type
    concat_output.quantization = copy.copy(dw_output1.quantization)

    graph.tensors += [ concat_output ]

    concat_option = ConcatenationOptionsT()
    concat_option.axis = 3

    concat_op = OperatorT()
    concat_op.opcodeIndex = make_builtin_opcode(model, BuiltinOperator.CONCATENATION)
    concat_op.inputs = [ dw_op1.outputs[0], dw_output2_id ]
    concat_op.outputs = [ len(graph.tensors)-1 ]
    concat_op.builtinOptionsType = BuiltinOptions.ConcatenationOptions
    concat_op.builtinOptions = concat_option
    graph.operators.insert(info.dw_op+3, concat_op)

    for operator in graph.operators[info.dw_op+4:]:
      for i, t in enumerate(operator.inputs):
        if t == dw_op1.outputs[0]:
          operator.inputs[i] = concat_op.outputs[0]

    return

  def transform(self, model, target):
    model = copy.deepcopy(model)
    graph = model.subgraphs[0]

    if target.type == "SPILL":
      self.spill_tensor(model, target.info)
    elif target.type == "SPLIT":
      self.split_tensor(model, target.info)

    return model
