import tensorflow as tf

print("TensorFlow version:", tf.__version__)
print("GPUs detected:", tf.config.list_physical_devices('GPU'))

if tf.config.list_physical_devices('GPU'):
    print("\n✅ GPU is available and TensorFlow can use it.")
else:
    print("\n❌ No GPU detected. TensorFlow is running on CPU only.")
    print("This is usually a missing/mismatched CUDA + cuDNN + TF version issue.")
