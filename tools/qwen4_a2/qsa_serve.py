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


class _InstallPack:
    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        from qsa_pack_impl import PrefillPack

        from vllm_ascend.models.qwen4_exp import lightning_indexer as li
        from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu

        if li.pack_qsa_group_indices_npu is not pack_qsa_group_indices_npu:
            raise RuntimeError("Unexpected LI-v2 pack implementation")
        li.pack_qsa_group_indices_npu = PrefillPack(pack_qsa_group_indices_npu)
        print(f"QSA Prefill pack installed on rank {self.rank}", flush=True)
        return result


class PackWorker(_InstallPack, NPUWorker):
    pass


class PackDecodeWorker(_InstallPack, QsaWorker):
    pass


class PackWideWorker(_InstallPack, WideQsaWorker):
    pass
