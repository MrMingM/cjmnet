"""A7 native loader and A1–A5 row-exact source-label audit."""
from gspr_context_propagation_a7.dataset_adapter import Dataset as NativeDataset
from gspr_context_propagation_a7.common import select_even
from gspr_fusion_interference_a1a5.dataset_adapter import Dataset as LabelledDataset


class Dataset(NativeDataset):
    audit_source = LabelledDataset.audit_source
    read_labelled = LabelledDataset.read_labelled

    def probes(self, indices, count):
        group = [[i for i in indices if self.keys[i][0] == scene] for scene in self.scenes]
        return {i for batch in group for i in select_even(batch, count)}
