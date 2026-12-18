import argparse
import gc
import hashlib
import json
import os
import re
import time
import torch

try:
    import tensorrt as trt
    HAS_TENSORRT = True
except ImportError:
    trt = None
    HAS_TENSORRT = False

DEFAULT_TRT_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trt_cache")
FALLBACK_DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

# (name, (portrait_wh, square_wh, landscape_wh), full_canvas_max_side)
DEPTH_QUALITY_PRESETS = [
    ("Fast",     ((196, 280), (238, 238), (280, 196)), 560),
    ("Balanced", ((252, 350), (294, 294), (350, 252)), 784),
    ("Ultra",    ((308, 434), (364, 364), (434, 308)), 1008),
]


def round14(val, minimum=140):
    return max(minimum, int(round(val / 14.0)) * 14)


def compute_full_bucket_hw(w_in, h_in, full_max_side):
    scale = full_max_side / float(max(w_in, h_in, 1))
    return (round14(w_in * scale), round14(h_in * scale))


def load_image_norm_stats(model_path):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if model_path and os.path.isdir(model_path):
        cfg_path = os.path.join(model_path, "preprocessor_config.json")
        if os.path.isfile(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                mean = data.get("image_mean", mean)
                std = data.get("image_std", std)
            except Exception:
                pass
    return mean, std


def _sanitize_model_tag(model_path):
    norm = os.path.normpath(model_path)
    leaf = os.path.basename(norm) or "dav2"
    if leaf.lower() in ("small", "base", "large"):
        parent = os.path.basename(os.path.dirname(norm))
        raw = f"{parent}_{leaf}" if parent else leaf
    else:
        raw = leaf
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", raw).strip("_").lower()[:28] or "dav2"
    digest = hashlib.sha1(model_path.encode("utf-8")).hexdigest()[:8]
    return f"{clean}_{digest}"


def get_sm_arch_tag():
    major, minor = torch.cuda.get_device_capability(0)
    return f"sm{major}{minor}"


def get_trt_version_tag():
    if not HAS_TENSORRT:
        return "notrt"
    parts = trt.__version__.split(".")
    return f"trt{'_'.join(parts[:2])}"


class _DepthAnythingExportWrapper(torch.nn.Module):
    def __init__(self, hf_model):
        super().__init__()
        self.model = hf_model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=pixel_values)
        return out.predicted_depth.unsqueeze(1)


class TrtBucketRunner:
    def __init__(self, engine_path, bw, bh, max_batch, runtime):
        self.engine_path = engine_path
        self.bw = bw
        self.bh = bh
        self.max_batch = max_batch

        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")

        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"Failed to create TensorRT execution context: {engine_path}")

        self.input_name = None
        self.output_name = None
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.input_name = name
            elif mode == trt.TensorIOMode.OUTPUT:
                self.output_name = name

        if not self.input_name or not self.output_name:
            raise RuntimeError(f"Unexpected TensorRT I/O bindings in {engine_path}")

        self._out_buf = torch.empty((max_batch, 1, bh, bw), device="cuda", dtype=torch.float32)

    def infer(self, batch_x, stream):
        if batch_x.dtype != torch.float32:
            batch_x = batch_x.float()
        if not batch_x.is_contiguous():
            batch_x = batch_x.contiguous()

        b_total = batch_x.shape[0]
        if b_total <= self.max_batch:
            return self._infer_chunk(batch_x, stream)

        chunks = []
        for s in range(0, b_total, self.max_batch):
            chunks.append(self._infer_chunk(batch_x[s : s + self.max_batch], stream).clone())
        return torch.cat(chunks, dim=0)

    def _infer_chunk(self, x_chunk, stream):
        b = x_chunk.shape[0]
        out = self._out_buf[:b]
        if not self.context.set_input_shape(self.input_name, (b, 3, self.bh, self.bw)):
            raise RuntimeError(f"TRT set_input_shape failed for {(b, 3, self.bh, self.bw)}")
        if not self.context.set_tensor_address(self.input_name, int(x_chunk.data_ptr())):
            raise RuntimeError(f"TRT set_tensor_address failed for input '{self.input_name}'")
        if not self.context.set_tensor_address(self.output_name, int(out.data_ptr())):
            raise RuntimeError(f"TRT set_tensor_address failed for output '{self.output_name}'")
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TRT execute_async_v3 returned False")
        return out

    def release(self):
        self._out_buf = None
        self.context = None
        self.engine = None


class TrtDepthEngineManager:
    def __init__(self, model_path, cache_dir=DEFAULT_TRT_CACHE_DIR, fp16=True, status_cb=None):
        if not HAS_TENSORRT:
            raise RuntimeError("tensorrt is not installed.")
        self.model_path = model_path
        self.cache_dir = cache_dir
        self.fp16 = bool(fp16)
        self.status_cb = status_cb
        os.makedirs(self.cache_dir, exist_ok=True)

        self.model_tag = _sanitize_model_tag(model_path)
        self.sm_tag = get_sm_arch_tag()
        self.trt_tag = get_trt_version_tag()
        self.prec_tag = "fp16" if self.fp16 else "fp32"

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.runners = {}  # (bw, bh, max_batch) -> TrtBucketRunner

    def _set_status(self, msg):
        if self.status_cb is not None:
            self.status_cb(msg)

    def onnx_path_for(self, bw, bh):
        return os.path.join(self.cache_dir, f"dav2_{self.model_tag}_{bw}x{bh}.onnx")

    def engine_path_for(self, bw, bh, max_batch):
        return os.path.join(
            self.cache_dir,
            f"dav2_{self.model_tag}_{bw}x{bh}_b{max_batch}_{self.prec_tag}_{self.sm_tag}_{self.trt_tag}.engine",
        )

    def get_preset_specs(self, preset_idx, frame_wh=None):
        _, buckets, full_max_side = DEPTH_QUALITY_PRESETS[preset_idx]
        specs = [
            (buckets[0][0], buckets[0][1], 24),  # Portrait
            (buckets[1][0], buckets[1][1], 24),  # Square
            (buckets[2][0], buckets[2][1], 24),  # Landscape
        ]
        if frame_wh is not None:
            fw, fh = compute_full_bucket_hw(frame_wh[0], frame_wh[1], full_max_side)
            specs.append((fw, fh, 1))
        return specs

    def best_loaded_bucket(self, sw, sh):
        """
        Pick whichever already-loaded TRT engine maximizes active unpadded pixel area
        for (sw, sh) using aspect-preserving replicate padding—preventing unexpected
        mid-playback TRT compiles on arbitrary cropped/windowed video aspect ratios.
        """
        best_key = None
        best_area = -1.0
        sw_f = float(max(sw, 1))
        sh_f = float(max(sh, 1))
        for key in self.runners:
            bw, bh, _ = key
            scale = min(bw / sw_f, bh / sh_f)
            rw = min(float(bw), sw_f * scale)
            rh = min(float(bh), sh_f * scale)
            area = rw * rh
            if area > best_area:
                best_area = area
                best_key = key
        return best_key

    def ensure_preset(self, preset_idx, frame_wh=None, keep_only_active=True):
        specs = self.get_preset_specs(preset_idx, frame_wh)
        if keep_only_active:
            keep_set = set(specs)
            stale = [k for k in self.runners if k not in keep_set]
            for k in stale:
                self.runners.pop(k).release()

        missing = [spec for spec in specs if spec not in self.runners]
        if not missing:
            return

        need_build = [spec for spec in missing if not os.path.isfile(self.engine_path_for(*spec))]
        if need_build:
            self._build_missing_engines(need_build)

        t0 = time.perf_counter()
        for bw, bh, max_batch in missing:
            epath = self.engine_path_for(bw, bh, max_batch)
            self.runners[(bw, bh, max_batch)] = TrtBucketRunner(epath, bw, bh, max_batch, self.runtime)
        dt = time.perf_counter() - t0
        print(f"[TRT] Loaded {len(missing)} cached engine(s) ({self.sm_tag}, {self.trt_tag}) in {dt:.2f}s.")

    def get_runner(self, bw, bh, max_batch=24, allow_build=False):
        key = (bw, bh, max_batch)
        runner = self.runners.get(key)
        if runner is not None:
            return runner

        epath = self.engine_path_for(bw, bh, max_batch)
        if not os.path.isfile(epath):
            if not allow_build:
                fallback = self.best_loaded_bucket(bw, bh)
                if fallback is not None:
                    return self.runners[fallback]
            self._build_missing_engines([key])
        runner = TrtBucketRunner(epath, bw, bh, max_batch, self.runtime)
        self.runners[key] = runner
        return runner

    def _build_missing_engines(self, specs):
        missing_onnx = []
        for bw, bh, _ in specs:
            opath = self.onnx_path_for(bw, bh)
            if not os.path.isfile(opath) and (bw, bh) not in missing_onnx:
                missing_onnx.append((bw, bh))

        if missing_onnx:
            self._export_onnx_shapes(missing_onnx)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        for idx, (bw, bh, max_batch) in enumerate(specs, start=1):
            opath = self.onnx_path_for(bw, bh)
            epath = self.engine_path_for(bw, bh, max_batch)
            self._set_status(f"TRT-Build {idx}/{len(specs)}")
            print(f"[TRT] Building {self.prec_tag.upper()} engine ({idx}/{len(specs)}): {os.path.basename(epath)} ...")
            t0 = time.perf_counter()
            self._compile_engine(opath, epath, bw, bh, max_batch)
            print(f"[TRT] Built {os.path.basename(epath)} in {time.perf_counter() - t0:.1f}s")

        self._set_status("TRT")

    def _load_hf_export_model(self):
        from transformers import AutoModelForDepthEstimation

        path = self.model_path
        use_local = os.path.exists(path)
        if not use_local and os.path.isabs(path):
            print(f"Local model path '{path}' not found; falling back to '{FALLBACK_DEPTH_MODEL_ID}'.")
            path = FALLBACK_DEPTH_MODEL_ID

        print(f"[TRT] Loading HuggingFace weights for one-time ONNX export: {path} ...")
        kwargs = {"local_files_only": use_local}
        try:
            model = AutoModelForDepthEstimation.from_pretrained(path, attn_implementation="eager", **kwargs)
        except TypeError:
            model = AutoModelForDepthEstimation.from_pretrained(path, **kwargs)
        except OSError:
            try:
                model = AutoModelForDepthEstimation.from_pretrained(path, attn_implementation="eager", local_files_only=False)
            except TypeError:
                model = AutoModelForDepthEstimation.from_pretrained(path, local_files_only=False)

        return model.float().eval().to("cuda")

    def _export_onnx_shapes(self, hw_list):
        self._set_status("ONNX-Export")
        hf_model = self._load_hf_export_model()
        wrapper = _DepthAnythingExportWrapper(hf_model).eval()

        try:
            with torch.inference_mode():
                for idx, (bw, bh) in enumerate(hw_list, start=1):
                    opath = self.onnx_path_for(bw, bh)
                    tmp_path = opath + ".tmp"
                    self._set_status(f"ONNX {idx}/{len(hw_list)}")
                    print(f"[TRT] Exporting ONNX ({idx}/{len(hw_list)}): {os.path.basename(opath)}")
                    dummy = torch.zeros((1, 3, bh, bw), device="cuda", dtype=torch.float32)
                    torch.onnx.export(
                        wrapper,
                        (dummy,),
                        tmp_path,
                        input_names=["pixel_values"],
                        output_names=["depth"],
                        dynamic_axes={"pixel_values": {0: "batch"}, "depth": {0: "batch"}},
                        opset_version=17,
                        do_constant_folding=True,
                        dynamo=False,
                    )
                    os.replace(tmp_path, opath)
        finally:
            del wrapper
            del hf_model
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def _prepare_onnx_for_trt11(self, onnx_path):
        fp16_onnx = onnx_path[:-5] + "_fp16.onnx"
        if os.path.isfile(fp16_onnx):
            return fp16_onnx
        try:
            from modelopt.onnx.autocast import convert_to_f16
        except ImportError as e:
            raise RuntimeError(
                "TensorRT 11+ requires FP16 ONNX conversion via 'nvidia-modelopt', "
                "or install TensorRT 10.x via: pip install \"tensorrt-cu13>=10.13,<11\""
            ) from e
        print(f"[TRT 11] AutoCasting ONNX to FP16: {os.path.basename(fp16_onnx)}")
        tmp_path = fp16_onnx + ".tmp"
        convert_to_f16(onnx_path=onnx_path, output_path=tmp_path)
        os.replace(tmp_path, fp16_onnx)
        return fp16_onnx

    def _compile_engine(self, onnx_path, engine_path, bw, bh, max_batch):
        builder = trt.Builder(self.logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, self.logger)
        config = builder.create_builder_config()
        # 512 MB workspace reduces WDDM VMM pressure when other graphics contexts exist
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)

        src_onnx = onnx_path
        if hasattr(trt.BuilderFlag, "FP16"):
            if self.fp16:
                config.set_flag(trt.BuilderFlag.FP16)
        else:
            if self.fp16:
                src_onnx = self._prepare_onnx_for_trt11(onnx_path)

        if not parser.parse_from_file(src_onnx):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError(f"ONNX parse failed for {src_onnx}:\n" + "\n".join(errs))

        input_name = network.get_input(0).name
        opt_batch = 1 if max_batch == 1 else min(8, max_batch)
        profile = builder.create_optimization_profile()
        profile.set_shape(
            input_name,
            (1, 3, bh, bw),
            (opt_batch, 3, bh, bw),
            (max_batch, 3, bh, bw),
        )
        config.add_optimization_profile(profile)

        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError(f"TensorRT build_serialized_network returned None for {engine_path}")

        tmp_path = engine_path + ".tmp"
        with open(tmp_path, "wb") as f:
            f.write(serialized)
        os.replace(tmp_path, engine_path)

    def release(self):
        for runner in self.runners.values():
            runner.release()
        self.runners.clear()


def main():
    from depth_worker import DEFAULT_DEPTH_MODEL_PATH

    parser = argparse.ArgumentParser(description="Prebuild static-bucket TensorRT engines for Depth Anything V2")
    parser.add_argument("--model", default=DEFAULT_DEPTH_MODEL_PATH)
    parser.add_argument("--cache-dir", default=DEFAULT_TRT_CACHE_DIR)
    parser.add_argument("--preset", choices=["fast", "balanced", "ultra", "all"], default="balanced")
    parser.add_argument("--full-wh", nargs=2, type=int, default=[2560, 1440], help="Reference screen W H for fullscreen engine")
    args = parser.parse_args()

    if not HAS_TENSORRT:
        raise SystemExit("tensorrt is not installed. Run: pip install \"tensorrt-cu13>=10.13,<11\" onnx onnxscript")

    mgr = TrtDepthEngineManager(args.model, cache_dir=args.cache_dir, fp16=True)
    preset_indices = [0, 1, 2] if args.preset == "all" else [{"fast": 0, "balanced": 1, "ultra": 2}[args.preset]]
    for idx in preset_indices:
        mgr.ensure_preset(idx, frame_wh=tuple(args.full_wh), keep_only_active=False)
    print("All requested TensorRT engines are built and cached.")


if __name__ == "__main__":
    main()