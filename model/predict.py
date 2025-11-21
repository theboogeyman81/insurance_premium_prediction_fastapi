import pickle
import pandas as pd
import sys




Model_Version = '1.0.0'
# Compatibility fix for sklearn version mismatch with _RemainderColsList
# This handles pickle files created with different sklearn versions
import sklearn.compose._column_transformer as ct_module

# Check if _RemainderColsList exists, if not create a compatibility class
if not hasattr(ct_module, '_RemainderColsList'):
    class _RemainderColsList(list):
        """Compatibility class for sklearn _RemainderColsList"""
        pass
    # Add to the module so pickle can find it
    ct_module._RemainderColsList = _RemainderColsList
    # Register in sys.modules for pickle's import system
    sys.modules['sklearn.compose._column_transformer._RemainderColsList'] = _RemainderColsList

# Custom unpickler to handle missing attributes gracefully
class CompatibleUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Handle _RemainderColsList specifically
        if module == 'sklearn.compose._column_transformer' and name == '_RemainderColsList':
            if not hasattr(ct_module, '_RemainderColsList'):
                class _RemainderColsList(list):
                    pass
                ct_module._RemainderColsList = _RemainderColsList
            return ct_module._RemainderColsList
        return super().find_class(module, name)

#import the ml model 
with open('model/model (1).pkl' , 'rb') as f:
    model = CompatibleUnpickler(f).load()


def predict_output(user_input:dict):
    input_df = pd.DataFrame(user_input)

    output = model.predict(input_df)[0]

    return output