import sys
import os
sys.path.append(os.path.join(os.getcwd(), 'src'))
import model
import inspect

print(f"Model file: {model.__file__}")
print(f"Signature: {inspect.signature(model.train_one_epoch)}")
