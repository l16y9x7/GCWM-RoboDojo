import base64
import io
import json
import threading
import urllib.request
from types import SimpleNamespace

import numpy as np
from PIL import Image

from policy_xpolicylab.model_api.server import make_server


def test_shared_sam3_api_round_trips_rgb_and_mask():
    class Backend:
        def __init__(self):
            self.calls = []

        def segment(self, image, **kwargs):
            self.calls.append((image.copy(), kwargs))
            return SimpleNamespace(
                found=True,
                score=0.9,
                box=[1.0, 2.0, 3.0, 4.0],
                mask=np.array([[True, False], [False, True]]),
                reason=None,
            )

    backend = Backend()
    server = make_server(backend, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        image = np.full((3, 4, 3), 17, dtype=np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="PNG")
        request_body = json.dumps(
            {
                "image_png": base64.b64encode(buffer.getvalue()).decode("ascii"),
                "text_prompt": "red block",
                "point": None,
                "min_score": 0.25,
            }
        ).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{server.server_port}/v1/sam3/segment",
            data=request_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            result = json.loads(response.read())

        assert len(backend.calls) == 1
        received_image, kwargs = backend.calls[0]
        assert np.array_equal(received_image, image)
        assert kwargs["text_prompt"] == "red block"
        assert kwargs["point"] is None and kwargs["min_score"] == 0.25
        assert len(kwargs["request_id"]) > 0
        assert result["found"] is True and result["score"] == 0.9
        with Image.open(io.BytesIO(base64.b64decode(result["mask_png"]))) as mask_image:
            assert np.array_equal(np.asarray(mask_image) > 0, [[True, False], [False, True]])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
