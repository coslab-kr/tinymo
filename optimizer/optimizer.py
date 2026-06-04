import tensorflow as tf
import numpy as np
from absl import flags
from absl import app

from tensorflow.python.platform import gfile
from tensorflow.lite.python import schema_py_generated as schema_fb

from memory_planner import GreedyMemoryPlanner
from graph_analyzer import GraphAnalyzer
from graph_transformer import GraphTransformer

import os
import flatbuffers

FLAGS = flags.FLAGS

flags.DEFINE_string("model", "model.tflite", "Model to optimize")
flags.DEFINE_integer("target", 0, 'Target peak memory usage (in bytes)')

def optimize(model, target):
  planner = GreedyMemoryPlanner()
  analyzer = GraphAnalyzer()
  transformer = GraphTransformer()

  plan = planner.plan(model)
  footprint = plan.memory_footprint()

  print("Original Memory Plan:", plan)
  print("Target Memory Usage: %d Bytes" % target)
  print("Peak Memory Usage: %d Bytes" % max(footprint))

  while target < max(footprint):
    opt_target = analyzer.analyze(model, plan)
    new_model = transformer.transform(model, opt_target)

    new_plan = planner.plan(new_model)
    new_footprint = new_plan.memory_footprint()

    print("New Memory Plan: ", new_plan)
    print("New Peak Memory Usage: %d Bytes" % max(new_footprint))

    if max(footprint) <= max(new_footprint):
      break

    model, plan = new_model, new_plan
    footprint = new_footprint

  print("Final Memory Plan: ", plan)
  print("Final Peak Memory Usage: %d Bytes" % max(footprint))

  return model

def main(argv):
  model_path = FLAGS.model
  if not os.path.isfile(model_path):
    print("Cannot open the input model: ", model_path)
    return

  with gfile.Open(model_path, "rb") as model_file:
    model_data = model_file.read()

  model_obj = schema_fb.Model.GetRootAsModel(model_data, 0)
  model = schema_fb.ModelT.InitFromObj(model_obj)

  opt_model = optimize(model, FLAGS.target)

  builder = flatbuffers.Builder(1024)
  opt_model_offset = opt_model.Pack(builder)
  builder.Finish(opt_model_offset, file_identifier=b"TFL3")
  opt_model_data = builder.Output()

  opt_model_path = model_path.replace(".tflite", ".opt.tflite")
  with gfile.Open(opt_model_path, "wb") as opt_model_file:
    opt_model_file.write(opt_model_data)

if __name__ == "__main__":
  app.run(main)

