import os
from typing import List

import keras
import tensorflow as tf
import coremltools as ct

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

CLASSES: List[str] = [
	"Ant",
	"Bedbug",
	"Chigger",
	"Flea",
	"Mosquito",
	"No_Bite",
	"Spider",
	"Tick",
]

#load the Keras model (keras 3 frontend)
model = keras.models.load_model("bs.h5", compile=False)

h, w, c = 224, 224, 3

#match keras preprocess_input(..., mode='caffe') used in test.py:
#convert RGB -> BGR
#subtract ImageNet mean [103.939, 116.779, 123.68] (B, G, R)
#no scaling (values are in 0..255 range)
image_input = ct.ImageType(
	name="image",
	shape=(1, h, w, 3),  # NHWC
	color_layout=ct.colorlayout.BGR,
	scale=1.0,
	bias=[-103.939, -116.779, -123.68],  # subtract mean in BGR order
)

classifier_cfg = ct.ClassifierConfig(CLASSES)

#freeze module so it can properly convert
class ModelModule(tf.Module):
	def __init__(self, model):
		super().__init__()
		self.model = model

	@tf.function(input_signature=[
		tf.TensorSpec(shape=(1, h, w, 3), dtype=tf.float32, name="image")
	])
	def __call__(self, image):
		y = self.model(image, training=False)
		return y

#export as a standard TensorFlow SavedModel (works with Keras 3)
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

module = ModelModule(model)
concrete = module.__call__.get_concrete_function()
frozen_func = convert_variables_to_constants_v2(concrete)
graph_def = frozen_func.graph.as_graph_def(add_shapes=True)

#tensorFlow graphdef placeholders use node names without the ":0" suffix
tf_input_node = frozen_func.inputs[0].name.split(":")[0]
tf_output_node = frozen_func.outputs[0].name.split(":")[0]

#embed metadata
image_input_graph = ct.ImageType(
	name=tf_input_node,
	shape=(1, h, w, 3),
	color_layout=ct.colorlayout.BGR,
	scale=1.0,
	bias=[-103.939, -116.779, -123.68],
)

mlmodel = ct.convert(
	graph_def,
	source="tensorflow",
	inputs=[image_input_graph],
	outputs=[ct.TensorType(name=tf_output_node)],
	classifier_config=classifier_cfg,
)

#test it
from PIL import ImageFile, Image
from numpy import expand_dims, argmax
from tensorflow.keras.applications.imagenet_utils import preprocess_input
from tensorflow.keras.preprocessing import image
original_image = Image.open("test.jpg")
original_image = original_image.convert('RGB')
original_image = original_image.resize((224, 224), Image.NEAREST)
numpy_image = image.img_to_array(original_image)
image_batch = expand_dims(numpy_image, axis=0)
processed_image = preprocess_input(image_batch, mode='caffe')
out_dict = model.predict({"input_layer": processed_image})
preds = out_dict[0]
pred_i = argmax(preds)
print(f"{CLASSES[pred_i]}, {preds[pred_i]:<.4f}")

out_path = os.environ.get("COREML_OUT", "bs.mlpackage")
mlmodel.save(out_path)
print(f"Saved Core ML model to: {out_path}")