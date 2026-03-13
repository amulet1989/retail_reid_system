import json
import numpy as np
import torch
import triton_python_backend_utils as pb_utils
import os
import urllib.request

# Importaciones de SAM2
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

class TritonPythonModel:
    def initialize(self, args):
        """Se ejecuta una sola vez al cargar el modelo."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint_path = "/tmp/sam2_hiera_tiny.pt"
        
        # 1. Descargar pesos si el contenedor es nuevo
        if not os.path.exists(checkpoint_path):
            print(f"Descargando pesos de SAM2 en {checkpoint_path}...")
            url = "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt"
            urllib.request.urlretrieve(url, checkpoint_path)
            
        # 2. Cargar modelo
        model_cfg = "sam2_hiera_t.yaml"
        self.sam2_model = build_sam2(model_cfg, checkpoint_path, device=self.device)
        self.predictor = SAM2ImagePredictor(self.sam2_model)

    def execute(self, requests):
        """Se ejecuta con cada petición de inferencia."""
        responses = []
        for request in requests:
            try:
                # 1. Obtener imagen de entrada y forzar contigüidad
                in_0 = pb_utils.get_input_tensor_by_name(request, "IMAGE")
                img_numpy = in_0.as_numpy()[0]
                img_numpy = np.ascontiguousarray(img_numpy)

                # 2. Heurística para el punto central del producto
                h, w = img_numpy.shape[:2]
                input_point = np.array([[w // 2, h // 2]])
                input_label = np.array([1])

                # 3. Inferencia de SAM2 sin saturar la VRAM
                with torch.inference_mode():
                    self.predictor.set_image(img_numpy)
                    masks, _, _ = self.predictor.predict(
                        point_coords=input_point,
                        point_labels=input_label,
                        multimask_output=False
                    )

                # 4. Manejo seguro de memoria GPU -> CPU
                if isinstance(masks, torch.Tensor):
                    masks = masks.cpu().numpy()

                # 5. Casting a 8-bits y preparación del tensor de salida
                best_mask = (masks[0] > 0.0).astype(np.uint8)
                best_mask_batched = np.expand_dims(best_mask, axis=0)
                out_mask = np.ascontiguousarray(best_mask_batched)

                out_tensor = pb_utils.Tensor("MASK", out_mask)
                responses.append(pb_utils.InferenceResponse(output_tensors=[out_tensor]))

            except Exception as e:
                # 6. Fallback de emergencia (Dummy Tensor)
                print(f"CRITICAL ERROR SAM2: {str(e)}")
                h, w = img_numpy.shape[:2] if 'img_numpy' in locals() else (512, 512)
                dummy = np.zeros((1, h, w), dtype=np.uint8)
                out_tensor = pb_utils.Tensor("MASK", dummy)
                responses.append(pb_utils.InferenceResponse(
                    output_tensors=[out_tensor],
                    error=pb_utils.TritonError(f"Fallo interno SAM2: {str(e)}")
                ))
                
        return responses

    def finalize(self):
        """Limpieza de VRAM al descargar el modelo."""
        self.sam2_model = None
        self.predictor = None
        torch.cuda.empty_cache()