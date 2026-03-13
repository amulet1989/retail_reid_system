import tritonclient.grpc as grpcclient
import numpy as np
from app.core.config import settings
import cv2

class TritonInferenceService:
    def __init__(self):
        try:
            # Ampliar el límite de gRPC a 100 MB (104857600 bytes)
            MAX_GRPC_MESSAGE_SIZE = 104857600
            
            self.client = grpcclient.InferenceServerClient(
                url=settings.TRITON_GRPC_URL,
                channel_args=[
                    ('grpc.max_send_message_length', MAX_GRPC_MESSAGE_SIZE),
                    ('grpc.max_receive_message_length', MAX_GRPC_MESSAGE_SIZE)
                ]
            )
        except Exception as e:
            print(f"Error conectando a Triton: {e}")

    def decode_image(self, image_bytes: bytes) -> np.ndarray:
        """Decodifica los bytes de la imagen a un array de numpy (BGR)."""
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return img

    def get_sam2_mask(self, img_bgr: np.ndarray) -> np.ndarray:
        """Llama a SAM2 en Triton para obtener la máscara del objeto principal."""
        orig_h, orig_w = img_bgr.shape[:2]
        
        # Redimensionar la imagen si es muy grande (límite 1024px) para cuidar gRPC y VRAM
        max_dim = 512 #1024
        scale = min(max_dim / orig_w, max_dim / orig_h)
        
        if scale < 1.0:
            new_w, new_h = int(orig_w * scale), int(orig_h * scale)
            img_to_send = cv2.resize(img_bgr, (new_w, new_h))
        else:
            img_to_send = img_bgr
            
        img_rgb = cv2.cvtColor(img_to_send, cv2.COLOR_BGR2RGB)

        # VITAL: Forzar la alineación de memoria en C antes de enviar
        input_data = np.ascontiguousarray(np.expand_dims(img_rgb, axis=0))
        
        inputs = [grpcclient.InferInput("IMAGE", input_data.shape, "UINT8")]
        inputs[0].set_data_from_numpy(input_data)
        
        outputs = [grpcclient.InferRequestedOutput("MASK")]
        
        response = self.client.infer(model_name="sam2", inputs=inputs, outputs=outputs)
        mask = response.as_numpy("MASK")[0]
        
        # Volver a escalar la máscara binaria al tamaño de la imagen original
        if scale < 1.0:
            mask = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            
        return mask

    def apply_mask(self, img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Aplica la máscara a la imagen, poniendo el fondo en negro."""
        # Convertir probabilidades de máscara a binaria (umbral 0.5)
        binary_mask = (mask > 0.5).astype(np.uint8)
        
        # Aplicar la máscara (las áreas fuera de la máscara serán negras)
        img_clean = cv2.bitwise_and(img_bgr, img_bgr, mask=binary_mask)
        return img_clean

    def preprocess_for_dinov2(self, img_bgr: np.ndarray) -> np.ndarray:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224))
        img_normalized = img_resized.astype(np.float32) / 255.0
        # Transpose crea una vista no contigua, hay que forzar la contigüidad
        img_transposed = np.transpose(img_normalized, (2, 0, 1))
        
        return np.ascontiguousarray(np.expand_dims(img_transposed, axis=0))

    def get_global_embedding(self, image_bytes: bytes) -> np.ndarray:
        """
        Orquesta el pipeline completo con Fallback: 
        Decodifica -> Intenta SAM2 (si falla, usa original) -> DINOv2
        """
        # 1. Decodificar
        img_bgr = self.decode_image(image_bytes)
        img_para_dino = img_bgr # Por defecto, asumimos que usaremos la original
        
        # 2. Intentar quitar el fondo con SAM2
        try:
            mask = self.get_sam2_mask(img_bgr)
            
            # Verificar si Triton nos devolvió un tensor vacío (El bug que estás sufriendo)
            if mask is None or mask.size == 0:
                print("⚠️ WARNING: SAM2 devolvió una máscara vacía. Usando imagen original.")
            else:
                img_para_dino = self.apply_mask(img_bgr, mask)
                print("✅ SAM2 aplicó la máscara correctamente.")
                
        except Exception as e:
            print(f"⚠️ ERROR en SAM2 ({str(e)}). Degradación elegante: Usando imagen original.")
        
        # 3. Extraer embedding con DINOv2 (Esto nunca debe fallar)
        input_data = self.preprocess_for_dinov2(img_para_dino)
        
        inputs = [grpcclient.InferInput("IMAGE", input_data.shape, "FP32")]
        inputs[0].set_data_from_numpy(input_data)
        
        outputs = [grpcclient.InferRequestedOutput("EMBEDDING")]
        
        response = self.client.infer(model_name="dinov2", inputs=inputs, outputs=outputs)
        embedding = response.as_numpy("EMBEDDING")
        
        return embedding[0]