import numpy as np

with open("train-images-idx3-ubyte", "rb") as f:
     #convert bytes to numpy array 
     images = np.frombuffer(f.read(),np.uint8, offset=16).reshape(-1,28,28)  

     print(len(images))


with open("train-labels-idx1-ubyte", "rb") as f:
     #convert bytes to numpy array 
     labels = np.frombuffer(f.read(),np.uint8, offset=8)
     print(len(labels))



