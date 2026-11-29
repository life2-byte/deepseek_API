import base64
import json
from pathlib import Path

import numpy as np
import wasmtime


WASM_PATH = Path(__file__).parent / "sha3_wasm_bg.wasm"


class DeepSeekPoWSolver:
    def __init__(self):
        engine = wasmtime.Engine()

        with open(WASM_PATH, "rb") as f:
            module = wasmtime.Module(engine, f.read())

        self.store = wasmtime.Store(engine)

        linker = wasmtime.Linker(engine)
        linker.define_wasi()

        self.instance = linker.instantiate(self.store, module)

        self.memory = self.instance.exports(self.store)["memory"]
        self.solve_fn = self.instance.exports(self.store)["wasm_solve"]
        self.stack_fn = self.instance.exports(self.store)[
            "__wbindgen_add_to_stack_pointer"
        ]
        self.alloc_fn = self.instance.exports(self.store)[
            "__wbindgen_export_0"
        ]

    def _write_string(self, value: str):
        encoded = value.encode("utf-8")

        ptr = self.alloc_fn(
            self.store,
            len(encoded),
            1,
        )

        view = self.memory.data_ptr(self.store)

        for i, byte in enumerate(encoded):
            view[ptr + i] = byte

        return ptr, len(encoded)

    def solve_answer(self, challenge: dict) -> int:
        challenge_text = challenge["challenge"]
        salt = challenge["salt"]
        expire_at = challenge["expire_at"]
        difficulty = challenge["difficulty"]

        prefix = f"{salt}_{expire_at}_"

        stack_pointer = self.stack_fn(
            self.store,
            -16,
        )

        try:
            challenge_ptr, challenge_len = self._write_string(
                challenge_text
            )

            prefix_ptr, prefix_len = self._write_string(
                prefix
            )

            self.solve_fn(
                self.store,
                stack_pointer,
                challenge_ptr,
                challenge_len,
                prefix_ptr,
                prefix_len,
                float(difficulty),
            )

            view = self.memory.data_ptr(self.store)

            status = int.from_bytes(
                bytes(
                    view[
                        stack_pointer:
                        stack_pointer + 4
                    ]
                ),
                "little",
                signed=True,
            )

            if status == 0:
                raise RuntimeError(
                    "DeepSeek PoW solver could not find a solution."
                )

            result = np.frombuffer(
                bytes(
                    view[
                        stack_pointer + 8:
                        stack_pointer + 16
                    ]
                ),
                dtype="float64",
            )[0]

            return int(result)

        finally:
            self.stack_fn(
                self.store,
                16,
            )

    def solve(self, challenge: dict) -> str:
        answer = self.solve_answer(challenge)

        payload = {
            "algorithm": challenge.get(
                "algorithm",
                "DeepSeekHashV1",
            ),
            "challenge": challenge["challenge"],
            "salt": challenge["salt"],
            "answer": answer,
            "signature": challenge["signature"],
            "target_path": challenge.get(
                "target_path",
                "/api/v0/chat/completion",
            ),
        }

        return base64.b64encode(
            json.dumps(payload).encode()
        ).decode()
