"""Predicate Perception Policy Client SDK

Full pipeline client for the diffusion policy service:
  1. Load or create reference keypoints
  2. Start an episode (first frame → CleanDIFT init → CoTracker init)
  3. Step through frames (CoTracker tracking → policy → actions)
"""
import json
import base64
import urllib.request
import urllib.error


class Client:
    """Client for the Predicate Perception diffusion policy service.

    Example (existing references):
        client = Client("http://localhost:8500")
        client.load_reference("/path/to/ref/banana")

        with open("frame0.jpg", "rb") as f:
            img = f.read()
        with open("depth0.bin", "rb") as f:
            depth = f.read()

        client.start_episode(
            image=img, depth=depth,
            joint_positions=[0.0]*7,
            intrinsics=[615, 615, 320, 240],
            category="banana",
        )

        # Control loop
        for frame_rgb, frame_depth, joints in sensor_stream():
            result = client.step(
                image=frame_rgb, depth=frame_depth,
                joint_positions=joints,
            )
            send_to_robot(result["action"])

        client.reset()
    """

    def __init__(self, host: str = "http://localhost:8500"):
        self.host = host.rstrip("/")

    def _post(self, path: str, data: dict, timeout: int = 60) -> dict:
        payload = json.dumps(data).encode()
        req = urllib.request.Request(
            f"{self.host}{path}",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())

    def _get(self, path: str, timeout: int = 10) -> dict:
        req = urllib.request.Request(f"{self.host}{path}")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())

    def health(self) -> bool:
        """Check if the service is reachable."""
        try:
            result = self._get("/health")
            return result.get("status") == "ok"
        except Exception:
            return False

    def config(self) -> dict:
        """Get model configuration."""
        return self._get("/config")

    def init_reference(
        self,
        image: bytes,
        task_prompt: str,
        object_prompts: list = None,
        kmeans_k: int = 8,
        topk_points: int = 3,
        save_dir: str = None,
    ) -> dict:
        """Create reference keypoints from an image using Gemini → SAM3 → CleanDIFT → KMeans.

        Args:
            image: Raw image bytes (JPEG/PNG)
            task_prompt: Task description for Gemini, e.g. "Pick up the banana"
            object_prompts: Optional override for object descriptions (skip Gemini)
            kmeans_k: K-means clusters per object mask
            topk_points: Top-k matches per reference keypoint
            save_dir: Directory to save reference outputs

        Returns:
            dict with n_ref, points_num, obs_dim, objects, save_dir
        """
        data = {
            "image": base64.b64encode(image).decode(),
            "task_prompt": task_prompt,
            "kmeans_k": kmeans_k,
            "topk_points": topk_points,
        }
        if object_prompts:
            data["object_prompts"] = object_prompts
        if save_dir:
            data["save_dir"] = save_dir
        return self._post("/init_reference", data, timeout=120)

    def load_reference(self, ref_dir: str) -> dict:
        """Load existing reference keypoints from disk.

        Args:
            ref_dir: Path to directory with ref_points.npy and ref_cleandift.npy

        Returns:
            dict with n_ref, feat_dim, points_num, obs_dim
        """
        return self._post("/load_reference", {"ref_dir": ref_dir})

    def start_episode(
        self,
        image: bytes,
        depth: bytes,
        intrinsics: list,
        eef_pose: list = None,
        joint_positions: list = None,
        category: str = None,
        ref_dir: str = None,
    ) -> dict:
        """Initialize tracking on the first frame of an episode.

        Args:
            image: Raw RGB image bytes (JPEG/PNG)
            depth: Raw depth bytes (float32 meters, uint16 mm, or PNG uint16)
            intrinsics: Camera intrinsics [fx, fy, cx, cy]
            eef_pose: 9-dim end-effector pose (position + rotation6d)
            joint_positions: 7 joint angles (alternative to eef_pose, uses FK)
            category: Object category for CleanDIFT prompt (e.g. "banana")
            ref_dir: Path to reference dir on server (auto-loads refs, no need to call load_reference)

        Returns:
            dict with keypoints_2d, points_3d
        """
        data = {
            "image": base64.b64encode(image).decode(),
            "depth": base64.b64encode(depth).decode(),
            "intrinsics": intrinsics,
        }
        if eef_pose is not None:
            data["eef_pose"] = eef_pose
        if joint_positions is not None:
            data["joint_positions"] = joint_positions
        if category:
            data["category"] = category
        if ref_dir:
            data["ref_dir"] = ref_dir
        return self._post("/start_episode", data, timeout=60)

    def step(
        self,
        image: bytes,
        depth: bytes,
        eef_pose: list = None,
        joint_positions: list = None,
    ) -> dict:
        """Process next frame and get action.

        Args:
            image: Raw RGB image bytes
            depth: Raw depth bytes
            eef_pose: 9-dim EE pose
            joint_positions: 7 joint angles (alternative to eef_pose)

        Returns:
            dict with:
                action: list of lists (n_action_steps × action_dim)
                keypoints_2d: tracked 2D keypoint positions
                points_3d: 3D keypoint positions
                frame: frame count
                inference_ms: total inference time
        """
        data = {
            "image": base64.b64encode(image).decode(),
            "depth": base64.b64encode(depth).decode(),
        }
        if eef_pose is not None:
            data["eef_pose"] = eef_pose
        if joint_positions is not None:
            data["joint_positions"] = joint_positions
        return self._post("/step", data, timeout=30)

    def predict(self, obs: list, eef_pose: list) -> dict:
        """Direct policy inference with pre-computed observations (debug/test).

        Args:
            obs: Flat list, length = n_obs_steps * obs_dim
            eef_pose: Flat list, length = n_obs_steps * ee_dim

        Returns:
            dict with action, action_pred, inference_ms
        """
        return self._post("/predict", {"obs": obs, "eef_pose": eef_pose})

    def reset(self) -> dict:
        """Reset episode state (keeps reference keypoints loaded)."""
        return self._post("/reset", {})
