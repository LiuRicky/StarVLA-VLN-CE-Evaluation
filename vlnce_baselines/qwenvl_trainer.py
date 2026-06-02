import copy
import gc
import json
import os
import random
import re
import sys
import time
import warnings
from collections import defaultdict
from typing import Any, Dict, Optional

import lmdb
import msgpack_numpy
import numpy as np
import torch
import tqdm
from habitat import logger
from habitat.utils.visualizations.utils import append_text_to_image
from habitat_baselines.common.baseline_registry import baseline_registry
from habitat_baselines.common.environments import get_env_class
from habitat_baselines.common.obs_transformers import apply_obs_transforms_batch
from habitat_baselines.common.tensorboard_utils import TensorboardWriter
from habitat_baselines.rl.ddppo.algo.ddp_utils import is_slurm_batch_job
from habitat_baselines.utils.common import batch_obs
from habitat_extensions.utils import generate_video, observations_to_image
from PIL import Image
from vlnce_baselines.common.aux_losses import AuxLosses
from vlnce_baselines.common.base_il_trainer import BaseVLNCETrainer
from vlnce_baselines.common.env_utils import construct_envs, construct_envs_auto_reset_false
from vlnce_baselines.common.utils import extract_instruction_tokens



def _get_config_value(config: Any, dotted_key: str, default: Any = None) -> Any:
    value = config
    for part in dotted_key.split("."):
        try:
            value = getattr(value, part)
        except AttributeError:
            return default
    return value


def _get_env_or_config(config: Any, env_key: str, dotted_key: str, default: Any = None) -> Any:
    value = os.environ.get(env_key)
    if value not in (None, ""):
        return value
    value = _get_config_value(config, dotted_key, default)
    return default if value is None else value


def _parse_server_ports(value: Any) -> list[int]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        return [int(port.strip()) for port in value.split(",") if port.strip()]
    if isinstance(value, (list, tuple)):
        return [int(port) for port in value]
    return [int(value)]


def _pack_numpy_array(obj: Any) -> Dict[bytes, Any]:
    if isinstance(obj, (np.ndarray, np.generic)):
        if obj.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported dtype: {obj.dtype}")
        if isinstance(obj, np.ndarray):
            return {
                b"__ndarray__": True,
                b"data": obj.tobytes(),
                b"dtype": obj.dtype.str,
                b"shape": obj.shape,
            }
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    raise TypeError(f"Unsupported type for msgpack numpy encoding: {type(obj)}")


def _unpack_numpy_array(obj: Dict[Any, Any]) -> Any:
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


class _CompatNumpyPacker:
    def __init__(self) -> None:
        import msgpack

        self._packer = msgpack.Packer(default=_pack_numpy_array, use_bin_type=True)

    def pack(self, obj: Any) -> bytes:
        return self._packer.pack(obj)


class _CompatMsgpackNumpy:
    Packer = _CompatNumpyPacker

    @staticmethod
    def packb(obj: Any, use_bin_type: bool = True) -> bytes:
        import msgpack

        return msgpack.packb(obj, default=_pack_numpy_array, use_bin_type=use_bin_type)

    @staticmethod
    def unpackb(data: bytes) -> Any:
        import msgpack

        return msgpack.unpackb(data, object_hook=_unpack_numpy_array, raw=False)


def _load_websocket_msgpack_numpy() -> Any:
    try:
        from deployment.model_server.tools import msgpack_numpy as websocket_msgpack_numpy

        return websocket_msgpack_numpy
    except ImportError:
        return _CompatMsgpackNumpy


class QwenVLOnlineClient:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: Optional[int] = 6694,
        api_key: Optional[str] = None,
        wait_timeout: int = 300,
    ) -> None:
        self._client = None
        self._ws = None
        self._server_metadata: Dict[str, Any] = {}
        self._msgpack_numpy = _load_websocket_msgpack_numpy()
        self._packer = self._msgpack_numpy.Packer()

        try:
            from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy

            self._client = WebsocketClientPolicy(host=host, port=port, api_key=api_key)
            try:
                self._server_metadata = self._client.get_server_metadata()
            except AttributeError:
                self._server_metadata = {}
            return
        except ImportError:
            pass

        self._connect(host=host, port=port, api_key=api_key, wait_timeout=wait_timeout)

    def _connect(
        self,
        host: str,
        port: Optional[int],
        api_key: Optional[str],
        wait_timeout: int,
    ) -> None:
        from websockets.sync.client import connect

        for proxy_key in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
            os.environ.pop(proxy_key, None)

        uri = f"ws://{host}:{port}" if port is not None else f"ws://{host}"
        headers = {"Authorization": f"Api-Key {api_key}"} if api_key else None
        deadline = time.time() + wait_timeout
        last_error = None

        while time.time() < deadline:
            try:
                kwargs = dict(
                    compression=None,
                    max_size=None,
                    open_timeout=150,
                    ping_interval=None,
                    ping_timeout=60,
                )
                if headers is not None:
                    kwargs["additional_headers"] = headers
                try:
                    self._ws = connect(uri, **kwargs)
                except TypeError:
                    if headers is not None:
                        kwargs.pop("additional_headers", None)
                        kwargs["extra_headers"] = headers
                    self._ws = connect(uri, **kwargs)
                self._server_metadata = msgpack_numpy.unpackb(self._ws.recv())
                return
            except Exception as exc:
                last_error = exc
                time.sleep(1)

        raise TimeoutError(f"Timed out connecting to Qwen-VL server at {uri}: {last_error}")

    def _pack(self, payload: Dict[str, Any]) -> bytes:
        if self._packer is not None:
            return self._packer.pack(payload)
        return msgpack_numpy.packb(payload, use_bin_type=True)

    def get_server_metadata(self) -> Dict[str, Any]:
        if self._client is not None:
            return self._server_metadata
        return self._server_metadata

    def predict_action(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self._client is not None:
            return self._client.predict_action(payload)

        if self._ws is None:
            raise RuntimeError("Qwen-VL websocket client is not connected")

        self._ws.send(self._pack(payload))
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        return self._msgpack_numpy.unpackb(response)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            return
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass


def _extract_online_output(response: Dict[str, Any]) -> str:
    if response.get("ok") is False:
        raise RuntimeError(f"Qwen-VL server inference failed: {response.get('error', response)}")

    data = response.get("data", response)
    if isinstance(data, str):
        return data.strip()
    if not isinstance(data, dict):
        return str(data).strip()

    output = data.get("output")
    if output is None:
        outputs = data.get("outputs", [])
        output = outputs[0] if outputs else ""
    return str(output).strip()


def _map_output_to_action(output: str) -> int:
    patterns = {
        0: re.compile(r"\bstop\b", re.IGNORECASE),
        1: re.compile(r"\b(?:is\s+)?move forward\b", re.IGNORECASE),
        2: re.compile(r"\b(?:is\s+)?turn left\b", re.IGNORECASE),
        3: re.compile(r"\b(?:is\s+)?turn right\b", re.IGNORECASE),
    }
    for action, pattern in patterns.items():
        if pattern.search(output):
            return action
    return 1


def sample_and_pad_images(images, num_frames=8, width=512, height=512):
    frames = copy.deepcopy(images)

    if len(frames) < num_frames:
        return frames
    
    latest_frame = frames[-1]
    sampled_indices = np.linspace(0, len(frames) - 1, num=num_frames - 1, endpoint=False, dtype=int)
    sampled_frames = [frames[i] for i in sampled_indices] + [latest_frame]
    return sampled_frames

@baseline_registry.register_trainer(name="qwenvl")
class QwenVLTrainer(BaseVLNCETrainer):
    def __init__(self, config=None, num_chunks=1, chunk_idx=0):
        self.num_chunks = num_chunks
        self.chunk_idx = chunk_idx

        super().__init__(config)

    def _make_dirs(self) -> None:
        if self.config.EVAL.SAVE_RESULTS:
            self._make_results_dir()

    def train(self) -> None:
        raise NotImplementedError

    def _eval_checkpoint(
        self,
        checkpoint_path: str,
        writer: TensorboardWriter,
    ) -> None:
        """Evaluates a single checkpoint.

        Args:
            checkpoint_path: path of checkpoint
            writer: tensorboard writer object
        """
        logger.info(f"checkpoint_path: {checkpoint_path}")

        model_name = os.path.basename(os.path.normpath(checkpoint_path))

        config = self.config.clone()
        split = config.EVAL.SPLIT

        config.defrost()
        config.TASK_CONFIG.DATASET.SPLIT = split
        config.TASK_CONFIG.DATASET.ROLES = ["guide"]
        config.TASK_CONFIG.DATASET.LANGUAGES = config.EVAL.LANGUAGES
        config.TASK_CONFIG.TASK.NDTW.SPLIT = split
        config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
        config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
        config.TASK_CONFIG.DATASET.NUM_CHUNKS = self.num_chunks
        config.TASK_CONFIG.DATASET.CHUNK_IDX = self.chunk_idx
        config.RESULTS_DIR = os.path.join(
            config.RESULTS_DIR, model_name, config.TASK_CONFIG.DATASET.TYPE, config.TASK_CONFIG.DATASET.SPLIT
        )
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        config.VIDEO_DIR = os.path.join(config.RESULTS_DIR, "videos")
        config.use_pbar = not is_slurm_batch_job()

        if len(config.VIDEO_OPTION) > 0:
            config.TASK_CONFIG.TASK.MEASUREMENTS.append("TOP_DOWN_MAP_VLNCE")

        config.freeze()

        if config.EVAL.SAVE_RESULTS:
            fname = os.path.join(
                config.RESULTS_DIR,
                f"{split}_{self.num_chunks}-{self.chunk_idx}.json",
            )
            if os.path.exists(fname):
                logger.info("skipping -- evaluation exists.")
                return

        server_host = str(
            _get_env_or_config(config, "QWENVL_SERVER_HOST", "EVAL.QWENVL_SERVER_HOST", "127.0.0.1")
        )
        env_server_port = os.environ.get("QWENVL_SERVER_PORT")
        if env_server_port not in (None, ""):
            server_port = int(env_server_port)
        else:
            server_ports = _parse_server_ports(
                _get_env_or_config(config, "QWENVL_SERVER_PORTS", "EVAL.QWENVL_SERVER_PORTS", [])
            )
            if server_ports:
                server_port = server_ports[self.chunk_idx % len(server_ports)]
            else:
                server_port = int(_get_config_value(config, "EVAL.QWENVL_SERVER_PORT", 6694))
        server_api_key = _get_env_or_config(
            config, "QWENVL_SERVER_API_KEY", "EVAL.QWENVL_SERVER_API_KEY", ""
        ) or None
        server_wait_timeout = int(
            _get_env_or_config(config, "QWENVL_SERVER_WAIT_TIMEOUT", "EVAL.QWENVL_SERVER_WAIT_TIMEOUT", 300)
        )
        max_new_tokens = int(
            _get_env_or_config(config, "QWENVL_MAX_NEW_TOKENS", "EVAL.QWENVL_MAX_NEW_TOKENS", 128)
        )
        num_video_frames = int(
            _get_env_or_config(config, "QWENVL_NUM_VIDEO_FRAMES", "EVAL.QWENVL_NUM_VIDEO_FRAMES", 8)
        )
        online_client = QwenVLOnlineClient(
            host=server_host,
            port=server_port,
            api_key=server_api_key,
            wait_timeout=server_wait_timeout,
        )
        logger.info(
            "connected to Qwen-VL server at %s:%s metadata=%s",
            server_host,
            server_port,
            online_client.get_server_metadata(),
        )

        envs = construct_envs_auto_reset_false(config, get_env_class(config.ENV_NAME))
        observations = envs.reset()
        observations = extract_instruction_tokens(observations, self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID)
        batch = batch_obs(observations, self.device)
        batch = apply_obs_transforms_batch(batch, self.obs_transforms)

        stats_episodes = {}

        past_rgbs = [[] for _ in range(envs.num_envs)]
        rgb_frames = [[] for _ in range(envs.num_envs)]  # this is for visualization, contains text and map

        if len(config.VIDEO_OPTION) > 0:
            os.makedirs(config.VIDEO_DIR, exist_ok=True)

        num_eps = sum(envs.number_of_episodes)
        if config.EVAL.EPISODE_COUNT > -1:
            num_eps = min(config.EVAL.EPISODE_COUNT, num_eps)

        pbar = tqdm.tqdm(total=num_eps) if config.use_pbar else None
        log_str = (
            f"[Ckpt: {checkpoint_path}]" " [Episodes evaluated: {evaluated}/{total}]" " [Time elapsed (s): {time}]"
        )
        start_time = time.time()

        assert envs.num_envs == 1

        queue_actions = []

        while envs.num_envs > 0 and len(stats_episodes) < num_eps:

            current_episodes = envs.current_episodes()

            if len(queue_actions) > 0:
                print(f"using queue...{queue_actions[0]}")
                outputs = envs.step([queue_actions[0]])
                queue_actions.pop(0)
                print(f"queue length after using...{len(queue_actions)}")

            else:
                curr_rgb = Image.fromarray(np.uint8(batch[0]["rgb"].cpu().numpy())).convert("RGB")

                past_and_current_rgbs = past_rgbs[0] + [curr_rgb]
                past_and_current_rgbs = sample_and_pad_images(past_and_current_rgbs, num_frames=num_video_frames)

                instruction = current_episodes[0].instruction.instruction_text

                frame_length = len(past_and_current_rgbs)
                print(f"input frame length {frame_length}")

                image_arrays = [np.asarray(img.convert("RGB"), dtype=np.uint8) for img in past_and_current_rgbs]
                response = online_client.predict_action(
                    {
                        "images": image_arrays,
                        "instruction": instruction,
                        "max_new_tokens": max_new_tokens,
                    }
                )
                outputs = _extract_online_output(response)
                print("Output is: ", outputs)

                actions = [_map_output_to_action(outputs)]
                print(actions)

                if actions[0] == 1:
                    try:
                        match = re.search(r"move forward (\d+) cm", outputs)
                        distance = int(match.group(1))
                    except:
                        distance = 25
                    if (distance % 25) != 0:
                        distance = min([25, 50, 75], key=lambda x: abs(x - distance))
                    outputs = envs.step([1])

                    for _ in range(int(distance // 25) - 1):
                        queue_actions.append(1)

                elif actions[0] == 2:
                    try:
                        match = re.search(r"turn left (\d+) degree", outputs)
                        degree = int(match.group(1))
                    except:
                        degree = 15
                    if (degree % 15) != 0:
                        degree = min([15, 30, 45], key=lambda x: abs(x - degree))
                    outputs = envs.step([2])

                    for _ in range(int(degree // 15) - 1):
                        queue_actions.append(2)
                    print(f"queue length: {len(queue_actions)}")

                elif actions[0] == 3:
                    try:
                        match = re.search(r"turn right (\d+) degree", outputs)
                        degree = int(match.group(1))
                    except:
                        degree = 15
                    if (degree % 15) != 0:
                        degree = min([15, 30, 45], key=lambda x: abs(x - degree))
                    outputs = envs.step([3])

                    for _ in range(int(degree // 15) - 1):
                        queue_actions.append(3)

                else:  # 0, stop
                    outputs = envs.step(actions)

            # print(outputs)
            # import pdb; pdb.set_trace()
            
            observations, _, dones, infos = [list(x) for x in zip(*outputs)]

            # reset envs and observations if necessary
            for i in range(envs.num_envs):
                past_rgbs[i].append(Image.fromarray(batch[0]["rgb"].cpu().numpy()).convert("RGB"))

                if len(config.VIDEO_OPTION) > 0:
                    frame = observations_to_image(observations[i], infos[i])
                    frame = append_text_to_image(frame, current_episodes[i].instruction.instruction_text)
                    rgb_frames[i].append(frame)

                if not dones[i]:
                    continue

                ep_id = current_episodes[i].episode_id
                stats_episodes[ep_id] = infos[i]
                observations[i] = envs.reset_at(i)[0]
                past_rgbs[i] = []

                if config.use_pbar:
                    pbar.update()
                else:
                    logger.info(
                        log_str.format(
                            evaluated=len(stats_episodes),
                            total=num_eps,
                            time=round(time.time() - start_time),
                        )
                    )

                if len(config.VIDEO_OPTION) > 0:
                    generate_video(
                        video_option=config.VIDEO_OPTION,
                        video_dir=config.VIDEO_DIR,
                        images=rgb_frames[i],
                        episode_id=ep_id,
                        checkpoint_idx="0",
                        metrics={"spl": stats_episodes[ep_id]["spl"]},
                        tb_writer=writer,
                    )
                    del stats_episodes[ep_id]["top_down_map_vlnce"]
                    rgb_frames[i] = []

            observations = extract_instruction_tokens(
                observations,
                self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID,
            )
            batch = batch_obs(observations, self.device)
            batch = apply_obs_transforms_batch(batch, self.obs_transforms)

            envs_to_pause = []
            next_episodes = envs.current_episodes()

            for i in range(envs.num_envs):
                if next_episodes[i].episode_id in stats_episodes:
                    envs_to_pause.append(i)

            (envs, batch, rgb_frames,) = self._pause_envs(
                envs_to_pause,
                envs,
                batch,
                rgb_frames,
            )

        online_client.close()
        envs.close()
        if config.use_pbar:
            pbar.close()

        if config.EVAL.SAVE_RESULTS:
            with open(fname, "w") as f:
                json.dump(stats_episodes, f, indent=4)

    @staticmethod
    def _pause_envs(
        envs_to_pause,
        envs,
        batch,
        rgb_frames=None,
    ):
        # pausing envs with no new episode
        if len(envs_to_pause) > 0:
            state_index = list(range(envs.num_envs))
            for idx in reversed(envs_to_pause):
                state_index.pop(idx)
                envs.pause_at(idx)

            # indexing along the batch dimensions
            for k, v in batch.items():
                batch[k] = v[state_index]

            if rgb_frames is not None:
                rgb_frames = [rgb_frames[i] for i in state_index]

        return (
            envs,
            batch,
            rgb_frames,
        )

    def eval(self) -> None:
        self.device = (
            torch.device("cuda", self.config.TORCH_GPU_ID) if torch.cuda.is_available() else torch.device("cpu")
        )
        if "tensorboard" in self.config.VIDEO_OPTION:
            assert len(self.config.TENSORBOARD_DIR) > 0, "Must specify a tensorboard directory for video display"
            os.makedirs(self.config.TENSORBOARD_DIR, exist_ok=True)
        if "disk" in self.config.VIDEO_OPTION:
            assert len(self.config.VIDEO_DIR) > 0, "Must specify a directory for storing videos on disk"

        with TensorboardWriter(self.config.TENSORBOARD_DIR, flush_secs=self.flush_secs) as writer:
            self._eval_checkpoint(
                self.config.EVAL_CKPT_PATH_DIR,
                writer,
            )
