# SPDX-License-Identifier: Apache-2.0
"""Opt-in worker for local Qwen4 validation. Install after the stock graph warmup."""

from qsa_fast import DecodeMetadata

from vllm_ascend.worker.worker import NPUWorker


class QsaWorker(NPUWorker):
    wide = False

    def compile_or_warm_up_model(self):
        from vllm.models.qwen4_exp.common import qsa_indexer

        result = super().compile_or_warm_up_model()
        current = qsa_indexer.build_qsa_metadata
        if current is qsa_indexer._build_qsa_metadata_torch:
            qsa_indexer.build_qsa_metadata = DecodeMetadata(current, wide=self.wide)
            print(f"QSA Decode AscendC installed on rank {self.rank}, wide={self.wide}", flush=True)
        elif not isinstance(current, DecodeMetadata):
            raise RuntimeError(f"Unexpected QSA implementation: {current}")
        return result


class WideQsaWorker(QsaWorker):
    wide = True
