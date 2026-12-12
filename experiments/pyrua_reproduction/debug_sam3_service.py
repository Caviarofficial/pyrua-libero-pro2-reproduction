import os
import traceback
from rpent.robots.components.sam3_server import Sam3Facade
class DebugSam3(Sam3Facade):
    def _load(self, checkpoint):
        super()._load(checkpoint)
        import torch
        def tensors(value):
            if isinstance(value, torch.Tensor): return [value]
            if isinstance(value, dict): return [t for v in value.values() for t in tensors(v)]
            if isinstance(value, (list, tuple)): return [t for v in value for t in tensors(v)]
            return []
        for name, module in self._model.named_modules():
            for attr, value in vars(module).items():
                if attr in {'_modules', '_parameters', '_buffers'}: continue
                for tensor in tensors(value):
                    if tensor.device.type != 'cpu': print('NON_CPU_ATTRIBUTE', name, attr, str(tensor.device), flush=True)

    def segment(self, *args, **kwargs):
        try: return super().segment(*args, **kwargs)
        except Exception:
            traceback.print_exc()
            raise
DebugSam3(os.environ['SAM3_CHECKPOINT_PATH']).serve(transport='http',host='127.0.0.1',port=19786,parent_watch=False)
