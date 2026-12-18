import torch

try:
    from cuda.bindings import runtime as cudart
    HAS_CUDA_GL_INTEROP = True
except ImportError:
    try:
        from cuda import cudart  # fallback for cuda-python 12.x
        HAS_CUDA_GL_INTEROP = True
    except ImportError:
        cudart = None
        HAS_CUDA_GL_INTEROP = False

GL_TEXTURE_2D = 0x0DE1


def _unpack_err(res):
    return res[0] if isinstance(res, tuple) else res


def _check_cuda(res, op_name):
    err = _unpack_err(res)
    if err != cudart.cudaError_t.cudaSuccess:
        try:
            err_name = cudart.cudaGetErrorName(err)[1].decode()
        except Exception:
            err_name = str(err)
        raise RuntimeError(f"{op_name} failed: {err_name}")
    return res


class CudaGlTextureCopier:
    """
    Zero-copy GPU->GPU bridge from a PyTorch CUDA tensor directly into an OpenGL texture
    (supports GL_RGBA8 for BGRA screen capture and GL_R16F for FP16 depth maps).
    Must be created and called on the thread that owns the active OpenGL context.
    """

    def __init__(self, gl_tex, label="tex"):
        self.label = label
        self.tex = gl_tex
        self.resource = None
        self.active = False

        if not HAS_CUDA_GL_INTEROP or not torch.cuda.is_available():
            return

        flags = cudart.cudaGraphicsRegisterFlags.cudaGraphicsRegisterFlagsWriteDiscard
        res = cudart.cudaGraphicsGLRegisterImage(int(gl_tex.glo), GL_TEXTURE_2D, flags)
        err, resource = res
        if err != cudart.cudaError_t.cudaSuccess or not resource or int(resource) == 0:
            try:
                err_name = cudart.cudaGetErrorName(err)[1].decode()
            except Exception:
                err_name = str(err)
            print(f"[GL-Interop] Disabled for {label} (register returned {err_name}); falling back to CPU upload.")
            return

        self.resource = resource
        self.active = True

    def copy_from_tensor(self, tensor_cuda, width_bytes, height, stream=None):
        if not self.active or self.resource is None:
            return False

        if not tensor_cuda.is_contiguous():
            tensor_cuda = tensor_cuda.contiguous()

        if stream is None:
            stream = torch.cuda.current_stream()
        stream_handle = int(stream.cuda_stream)

        _check_cuda(
            cudart.cudaGraphicsMapResources(1, self.resource, stream_handle),
            f"cudaGraphicsMapResources({self.label})",
        )
        try:
            _, cu_array = _check_cuda(
                cudart.cudaGraphicsSubResourceGetMappedArray(self.resource, 0, 0),
                f"cudaGraphicsSubResourceGetMappedArray({self.label})",
            )
            pitch_bytes = int(tensor_cuda.stride(0)) * int(tensor_cuda.element_size())
            _check_cuda(
                cudart.cudaMemcpy2DToArrayAsync(
                    cu_array,
                    0,
                    0,
                    int(tensor_cuda.data_ptr()),
                    pitch_bytes,
                    int(width_bytes),
                    int(height),
                    cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
                    stream_handle,
                ),
                f"cudaMemcpy2DToArrayAsync({self.label})",
            )
        finally:
            cudart.cudaGraphicsUnmapResources(1, self.resource, stream_handle)
        return True

    def unregister(self):
        if self.resource is not None and cudart is not None:
            try:
                cudart.cudaGraphicsUnregisterResource(self.resource)
            except Exception:
                pass
        self.resource = None
        self.active = False
