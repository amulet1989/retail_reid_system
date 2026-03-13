import json
import numpy as np
import torch
import triton_python_backend_utils as pb_utils

class TritonPythonModel:
    def initialize(self, args):
        """Se ejecuta una sola vez al cargar el modelo."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 1. Cargar DINOv2 desde PyTorch Hub
        self.model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
        self.model.to(self.device)
        self.model.eval()

    def execute(self, requests):
        """Se ejecuta con cada petición de inferencia."""
        responses = []
        for request in requests:
            try:
                # 1. Obtener imagen de entrada y enviar a la GPU
                in_0 = pb_utils.get_input_tensor_by_name(request, "IMAGE")
                img_numpy = in_0.as_numpy()
                img_tensor = torch.from_numpy(img_numpy).to(self.device)

                # 2. Inferencia de DINOv2 (solo forward pass)
                with torch.inference_mode():
                    features = self.model(img_tensor)

                # 3. GPU -> CPU, casting estricto y alineación de memoria
                embedding = features.cpu().numpy().astype(np.float32)
                out_embedding = np.ascontiguousarray(embedding)

                # 4. Empaquetar y responder
                out_tensor = pb_utils.Tensor("EMBEDDING", out_embedding)
                responses.append(pb_utils.InferenceResponse(output_tensors=[out_tensor]))
                
            except Exception as e:
                # 5. Fallback de emergencia (Dummy Tensor)
                print(f"CRITICAL ERROR DINOv2: {str(e)}")
                batch_size = img_numpy.shape[0] if 'img_numpy' in locals() else 1
                dummy = np.zeros((batch_size, 768), dtype=np.float32)
                out_tensor = pb_utils.Tensor("EMBEDDING", dummy)
                responses.append(pb_utils.InferenceResponse(
                    output_tensors=[out_tensor],
                    error=pb_utils.TritonError(f"Fallo interno DINOv2: {str(e)}")
                ))
                
        return responses

    def finalize(self):
        """Limpieza de VRAM al descargar el modelo."""
        self.model = None
        torch.cuda.empty_cache()