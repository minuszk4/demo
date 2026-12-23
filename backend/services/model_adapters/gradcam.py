"""Small, model-faithful Grad-CAM helpers shared by local adapters."""
from __future__ import annotations

import base64
import copy
import re
import threading
from pathlib import Path
from typing import Callable

import numpy as np


def node_outputs(node):
    return node.output


def _jpeg_data_url(image: np.ndarray) -> str:
    import cv2

    rgb = np.ascontiguousarray(np.clip(image[:, :, :3], 0, 255).astype(np.uint8))
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Could not encode Grad-CAM overlay.")
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


def _overlay(image: np.ndarray, activation: np.ndarray, alpha: float = 0.62) -> str | None:
    import cv2

    source = np.asarray(image)
    if source.ndim != 3 or source.shape[2] < 3:
        return None
    source = np.ascontiguousarray(np.clip(source[:, :, :3], 0, 255).astype(np.uint8))
    cam = np.asarray(activation, dtype=np.float32)
    cam = np.squeeze(cam)
    if cam.ndim != 2 or not np.isfinite(cam).all():
        return None
    cam = np.maximum(cam, 0.0)
    if float(cam.max()) - float(cam.min()) <= 1e-12:
        return None
    positive = cam[cam > 0]
    if positive.size < 2:
        return None
    # Suppress near-zero noise, then stretch the class-positive response. This
    # keeps a few extreme cells from flattening the visible face region.
    floor = float(np.percentile(positive, 20.0))
    ceiling = float(np.percentile(positive, 99.5))
    if not np.isfinite(ceiling) or ceiling <= max(floor, 1e-12):
        floor = 0.0
        ceiling = float(positive.max())
    if not np.isfinite(ceiling) or ceiling <= 1e-12:
        return None
    strength = np.clip((cam - floor) / max(ceiling - floor, 1e-12), 0.0, 1.0)
    strength = np.power(strength, 0.62)
    strength = cv2.resize(strength, (source.shape[1], source.shape[0]), interpolation=cv2.INTER_CUBIC)
    strength = np.clip(strength, 0.0, 1.0)
    strength = cv2.GaussianBlur(strength, (0, 0), sigmaX=max(0.7, min(source.shape[:2]) / 280.0))
    strength = np.clip((strength - 0.08) / 0.92, 0.0, 1.0)
    strength = np.power(strength, 0.78) * alpha
    heat_bgr = cv2.applyColorMap(np.uint8(np.clip(strength / alpha, 0.0, 1.0) * 255.0), cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    blended = np.clip(source.astype(np.float32) * (1.0 - strength[:, :, None]) + heat_rgb * strength[:, :, None], 0, 255)
    return _jpeg_data_url(blended.astype(np.uint8))


def render_torch_gradcam(
    model,
    tensor,
    image: np.ndarray,
    score_fn: Callable[[object], object],
    target_module=None,
) -> str | None:
    """Compute Grad-CAM at the last convolution (or an explicit layer).

    The normal ONNX/torch inference result is not changed. This helper runs a
    gradient-enabled forward pass solely to explain the fake-class score.
    """
    import torch

    if target_module is None:
        candidates = [module for module in model.modules() if isinstance(module, torch.nn.Conv2d)]
        if not candidates:
            raise ValueError("The model has no convolutional patch/feature layer for Grad-CAM.")
    else:
        candidates = [target_module]

    captured: dict[object, object] = {}

    def capture(module, _inputs, output):
        if isinstance(output, (tuple, list)):
            output = output[0]
        captured[module] = output

    handles = [module.register_forward_hook(capture) for module in candidates]
    try:
        model.eval()
        x = tensor.detach().clone().to(next(model.parameters()).device)
        x.requires_grad_(False)
        with torch.enable_grad():
            output = model(x)
            score = score_fn(output)
            if not isinstance(score, torch.Tensor):
                raise TypeError("Grad-CAM score_fn must return a differentiable tensor.")
            score = score.reshape(-1)[0]
            activation = gradients = None
            last_error = None
            # Some multi-head networks end in a spatial branch that is not used
            # for classification. Walk backward to the latest connected layer.
            for candidate in reversed(candidates):
                value = captured.get(candidate)
                if not isinstance(value, torch.Tensor) or value.ndim not in (3, 4):
                    continue
                try:
                    grad = torch.autograd.grad(
                        score, value, retain_graph=True, create_graph=False, allow_unused=True,
                    )[0]
                except RuntimeError as error:
                    last_error = error
                    continue
                if grad is not None:
                    activation, gradients = value, grad
                    break
            if activation is None or gradients is None:
                if last_error:
                    raise last_error
                raise ValueError("No spatial feature layer is connected to the selected fake-class score.")
        return render_activation_gradcam(image, activation, gradients)
    finally:
        for handle in handles:
            handle.remove()


def render_activation_gradcam(image: np.ndarray, activation, gradients) -> str | None:
    """Render a Grad-CAM map from a selected feature tensor and its gradient."""
    import torch

    if activation.ndim == 4:
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))[0, 0]
    elif activation.ndim == 3:
        token_features = activation[:, 1:, :]
        token_gradients = gradients[:, 1:, :]
        weights = token_gradients.mean(dim=1, keepdim=True)
        token_cam = torch.relu((weights * token_features).sum(dim=-1))[0]
        side = int(round(token_cam.numel() ** 0.5))
        if side * side != token_cam.numel():
            raise ValueError(f"Patch-token count {token_cam.numel()} is not a square grid.")
        cam = token_cam.reshape(side, side)
    else:
        raise ValueError("Grad-CAM features must be spatial maps or patch tokens.")
    return _overlay(image, cam.detach().float().cpu().numpy())


def render_transformer_gradcam(model, pixel_values, image: np.ndarray, fake_class_index: int) -> str | None:
    """Grad-CAM over a transformer's final patch-token representation."""
    import torch

    captured: dict[str, object] = {}
    target = None
    # For CLS classifiers the last token output can have gradients only at CLS.
    # Hook the penultimate encoder block so the final attention layer propagates
    # the class evidence back to patch tokens.
    block_outputs = []
    for name, module in model.named_modules():
        match = re.search(r"(?:^|\.)vit\.encoder\.layer\.(\d+)\.output$", name)
        if match:
            block_outputs.append((int(match.group(1)), module))
    if len(block_outputs) >= 2:
        block_outputs.sort(key=lambda row: row[0])
        target = block_outputs[-2][1]
    else:
        # Hugging Face ViT exposes the final layer normalization over CLS + patches.
        for name, module in model.named_modules():
            if name.endswith("vit.layernorm") or name.endswith("vit.layernorm_before"):
                target = module
    if target is None:
        # Fallback to the last patch projection, still differentiated through
        # all later attention blocks and the classifier head.
        candidates = [module for module in model.modules() if isinstance(module, torch.nn.Conv2d)]
        if not candidates:
            raise ValueError("No token or patch-embedding layer is available for Grad-CAM.")
        return render_torch_gradcam(
            model,
            pixel_values,
            image,
            lambda out: out.logits[:, fake_class_index].sum(),
            target_module=candidates[-1],
        )

    def capture(_module, _inputs, output):
        captured["activation"] = output

    handle = target.register_forward_hook(capture)
    try:
        model.eval()
        x = pixel_values.detach().clone().to(next(model.parameters()).device)
        with torch.enable_grad():
            result = model(pixel_values=x)
            activation = captured.get("activation")
            if not isinstance(activation, torch.Tensor) or activation.ndim != 3:
                raise ValueError("The transformer token layer did not return [batch, tokens, channels].")
            score = result.logits[:, fake_class_index].sum()
            gradient = torch.autograd.grad(score, activation, retain_graph=False, create_graph=False)[0]
            # The first token is CLS. Remaining square tokens form the face map.
            tokens = activation[:, 1:, :]
            grads = gradient[:, 1:, :]
            weights = grads.mean(dim=1, keepdim=True)
            values = torch.relu((weights * tokens).sum(dim=-1))[0]
            side = int(round(values.numel() ** 0.5))
            if side * side != values.numel():
                raise ValueError(f"Patch-token count {values.numel()} is not a square grid.")
            cam = values.reshape(side, side)
        return _overlay(image, cam.detach().float().cpu().numpy())
    finally:
        handle.remove()


class OnnxGradCamMirror:
    """Lazy, parity-checked PyTorch mirror used only to compute ONNX Grad-CAM.

    Inference remains on the original ONNX Runtime session. If an ONNX graph
    cannot be translated faithfully, the adapter reports Grad-CAM unavailable
    instead of returning a substitute heatmap.
    """

    def __init__(
        self,
        onnx_path: str,
        input_name: str,
        tolerance: float = 0.02,
        output_name: str | None = None,
        target_output_name: str | None = None,
    ) -> None:
        self.onnx_path = str(onnx_path)
        self.input_name = str(input_name)
        self.tolerance = float(tolerance)
        self.output_name = output_name
        self.target_output_name = target_output_name
        self._model = None
        self._intermediate_session = None
        self._error: str | None = None
        self._lock = threading.Lock()
        self._render_lock = threading.Lock()

    @staticmethod
    def _prepare_model(path_or_model, upcast_fp16: bool = False):
        import onnx
        import numpy as np
        from onnx import TensorProto, helper, numpy_helper

        model = onnx.load(path_or_model) if isinstance(path_or_model, (str, Path)) else copy.deepcopy(path_or_model)
        if upcast_fp16:
            for index, initializer in enumerate(model.graph.initializer):
                if initializer.data_type == TensorProto.FLOAT16:
                    value = numpy_helper.to_array(initializer).astype(np.float32)
                    model.graph.initializer[index].CopyFrom(numpy_helper.from_array(value, initializer.name))
        initializers = {item.name: item for item in model.graph.initializer}
        removed_nodes = []
        added_initializers = []
        added_nodes = []
        for node in list(model.graph.node):
            if node.op_type == "Reshape":
                for attr in list(node.attribute):
                    if attr.name == "allowzero":
                        node.attribute.remove(attr)
            elif node.op_type == "ReduceMean" and len(node.input) > 1 and node.input[1] in initializers:
                axes = numpy_helper.to_array(initializers[node.input[1]]).astype(int).reshape(-1).tolist()
                node.attribute.extend([helper.make_attribute("axes", axes)])
                del node.input[1]
                for attr in list(node.attribute):
                    if attr.name == "noop_with_empty_axes":
                        node.attribute.remove(attr)
            elif node.op_type == "Cast" and node.input and node.input[0] in initializers:
                target = next((helper.get_attribute_value(attr) for attr in node.attribute if attr.name == "to"), None)
                if target in (TensorProto.FLOAT, TensorProto.FLOAT16):
                    dtype = np.float32 if target == TensorProto.FLOAT else np.float16
                    value = numpy_helper.to_array(initializers[node.input[0]]).astype(dtype)
                    added_initializers.append(numpy_helper.from_array(value, node.output[0]))
                    removed_nodes.append(node)
            elif node.op_type == "Clip" and len(node.input) >= 2:
                # The exported PE models use a static scalar lower bound and no upper bound.
                # Translate that equivalent operation to Max so it stays differentiable.
                if node.input[1] and (len(node.input) < 3 or not node.input[2]):
                    node.op_type = "Max"
                    del node.input[2:]
                elif node.input[1] and node.input[2]:
                    intermediate = f"{node.output[0]}__gradcam_lower_clipped"
                    max_node = helper.make_node("Max", [node.input[0], node.input[1]], [intermediate])
                    min_node = helper.make_node("Min", [intermediate, node.input[2]], list(node.output))
                    added_nodes.extend([max_node, min_node])
                    removed_nodes.append(node)

        for node in removed_nodes:
            model.graph.node.remove(node)
        model.graph.node.extend(added_nodes)
        model.graph.initializer.extend(added_initializers)
        for opset in model.opset_import:
            if opset.domain == "" and opset.version > 17:
                opset.version = 17
        onnx.checker.check_model(model)
        return model

    @staticmethod
    def _extract_suffix(model, target_name: str, output_name: str):
        """Build a small ONNX subgraph from an intermediate token tensor to logits."""
        import onnx
        from onnx import helper

        inferred = onnx.shape_inference.infer_shapes(model)
        input_info = next(
            (item for item in list(inferred.graph.value_info) + list(inferred.graph.output)
             if item.name == target_name), None
        )
        output_info = next((item for item in inferred.graph.output if item.name == output_name), None)
        if input_info is None or output_info is None:
            raise ValueError("Could not infer ONNX input/output shapes for the Grad-CAM suffix.")

        needed = {output_name}
        selected_nodes = []
        initializer_names = {item.name for item in inferred.graph.initializer}
        for node in reversed(inferred.graph.node):
            # Treat the selected feature as a graph input and stop at its producer.
            if target_name in node.output:
                continue
            if any(name in needed for name in node.output):
                selected_nodes.append(copy.deepcopy(node))
                needed.update(name for name in node.input if name and name != target_name)
        selected_nodes.reverse()
        produced_names = {name for node in selected_nodes for name in node_outputs(node)}
        missing = needed - initializer_names - {target_name} - produced_names
        # The set above also includes tensor values generated by selected nodes.
        if missing:
            raise ValueError("Grad-CAM suffix has unresolved inputs: " + ", ".join(sorted(missing)[:6]))
        initializer = [copy.deepcopy(item) for item in inferred.graph.initializer if item.name in needed]
        value_info = [
            copy.deepcopy(item) for item in inferred.graph.value_info
            if item.name in needed and item.name not in {target_name, output_name}
        ]
        graph = helper.make_graph(
            selected_nodes,
            inferred.graph.name + "_gradcam_suffix",
            [copy.deepcopy(input_info)],
            [copy.deepcopy(output_info)],
            initializer=initializer,
            value_info=value_info,
        )
        suffix = copy.deepcopy(inferred)
        suffix.graph.CopyFrom(graph)
        onnx.checker.check_model(suffix)
        return suffix

    def _load(self):
        if self._model is not None:
            return self._model
        if self._error:
            return None
        with self._lock:
            if self._model is not None:
                return self._model
            if self._error:
                return None
            try:
                from onnx2torch import convert
                graph = None
                if self.target_output_name:
                    import onnx
                    import onnxruntime as ort

                    source = onnx.load(self.onnx_path)
                    suffix = self._extract_suffix(source, self.target_output_name, str(self.output_name))
                    inferred = onnx.shape_inference.infer_shapes(source)
                    value_info = next(
                        item for item in list(inferred.graph.value_info) + list(inferred.graph.output)
                        if item.name == self.target_output_name
                    )
                    intermediate = copy.deepcopy(inferred)
                    if all(item.name != self.target_output_name for item in intermediate.graph.output):
                        intermediate.graph.output.append(copy.deepcopy(value_info))
                    self._intermediate_session = ort.InferenceSession(
                        intermediate.SerializeToString(), providers=["CPUExecutionProvider"]
                    )
                    graph = self._prepare_model(suffix)
                else:
                    graph = self._prepare_model(self.onnx_path)
                self._model = convert(graph).eval().cpu()
            except Exception as error:
                self._error = f"ONNX-to-autograd mirror unavailable: {type(error).__name__}: {str(error)[:200]}"
        return self._model

    @staticmethod
    def _output_tensor(output):
        import torch

        if isinstance(output, (tuple, list)):
            output = output[0]
        if not isinstance(output, torch.Tensor):
            raise TypeError("Converted ONNX graph returned a non-tensor output.")
        return output

    def render(
        self,
        input_array: np.ndarray,
        expected_output: np.ndarray,
        image: np.ndarray,
        score_fn: Callable[[object], object],
    ) -> tuple[str | None, str | None]:
        with self._render_lock:
            return self._render_once(input_array, expected_output, image, score_fn)

    def _render_once(
        self,
        input_array: np.ndarray,
        expected_output: np.ndarray,
        image: np.ndarray,
        score_fn: Callable[[object], object],
    ) -> tuple[str | None, str | None]:
        import torch

        model = self._load()
        if model is None:
            return None, self._error
        try:
            x = torch.from_numpy(np.ascontiguousarray(input_array, dtype=np.float32)).cpu()
            if self.target_output_name and self._intermediate_session is not None:
                output_name = self.output_name
                if not output_name:
                    raise ValueError("The ONNX output name is required for a Grad-CAM suffix.")
                expected_output_live, feature_array = self._intermediate_session.run(
                    [output_name, self.target_output_name], {self.input_name: np.asarray(input_array, dtype=np.float32)}
                )
                reference = np.asarray(expected_output, dtype=np.float32)
                max_error = float(np.max(np.abs(np.asarray(expected_output_live) - reference)))
                allowed = self.tolerance + 0.005 * float(np.max(np.abs(reference)))
                if max_error > allowed:
                    raise ValueError(f"Intermediate ONNX output changed (max abs error {max_error:.6g}).")
                feature = torch.from_numpy(np.ascontiguousarray(feature_array)).detach().requires_grad_(True)
                with torch.enable_grad():
                    suffix_output = self._output_tensor(model(feature))
                    suffix_score = score_fn(suffix_output)
                    if not isinstance(suffix_score, torch.Tensor):
                        raise TypeError("Grad-CAM score_fn must return a differentiable tensor.")
                    gradient = torch.autograd.grad(
                        suffix_score.reshape(-1)[0], feature, retain_graph=False, create_graph=False,
                    )[0]
                suffix_values = suffix_output.detach().cpu().numpy()
                suffix_error = float(np.max(np.abs(suffix_values - np.asarray(expected_output_live))))
                suffix_limit = self.tolerance + 0.005 * float(np.max(np.abs(expected_output_live)))
                if not np.isfinite(suffix_error) or suffix_error > suffix_limit:
                    raise ValueError(f"Grad-CAM suffix failed ONNX parity check (max abs error {suffix_error:.6g}).")
                return render_activation_gradcam(image, feature, gradient), None

            with torch.no_grad():
                mirror_output = self._output_tensor(model(x)).detach().cpu().numpy()
            reference = np.asarray(expected_output, dtype=np.float32)
            if mirror_output.shape != reference.shape:
                raise ValueError(f"Autograd mirror output shape differs from ONNX: {mirror_output.shape} vs {reference.shape}.")
            max_error = float(np.max(np.abs(mirror_output - reference))) if reference.size else 0.0
            allowed = self.tolerance + 0.005 * float(np.max(np.abs(reference)))
            if not np.isfinite(max_error) or max_error > allowed:
                raise ValueError(f"Autograd mirror failed ONNX parity check (max abs error {max_error:.6g}, limit {allowed:.6g}).")
            layer_norms = [
                module for module in model.modules()
                if type(module).__name__.casefold() in {"layernorm", "onnxlayernorm"}
            ]
            # The last two normalizations in these exported ViTs can be after
            # token pooling or carry gradients only through CLS. The prior
            # normalization retains class-dependent gradients for patch tokens.
            target = layer_norms[-3] if len(layer_norms) >= 3 else (layer_norms[-1] if layer_norms else None)
            overlay = render_torch_gradcam(model, x, image, score_fn=score_fn, target_module=target)
            return overlay, None
        except Exception as error:
            self._error = f"{type(error).__name__}: {str(error)[:200]}"
            return None, self._error
