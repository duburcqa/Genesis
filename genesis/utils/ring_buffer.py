import torch

import genesis as gs


class TensorRingBuffer:
    """
    A ring of tensors over a preallocated buffer, its first dimension the slots.

    Parameters
    ----------
    buffer : torch.Tensor
        The buffer holding every slot, shaped ``(N, *shape)``.
    idx : torch.Tensor, optional
        The slot of the most recent tensor, as a mutable 0D integer tensor on the host. Two rings sharing it rotate
        together. A fresh one starts at -1.
    """

    def __init__(self, buffer: torch.Tensor, idx: torch.Tensor | None = None):
        self.buffer = buffer
        self.N = buffer.shape[0]
        if idx is None:
            # Host memory is critical for performance and must be preserved: this index only ever selects a slot, and
            # reading a device-resident one back on the host would block on the device queue at every access
            self.idx = torch.tensor(-1, dtype=gs.tc_int, device="cpu")
        else:
            self.idx = idx

    def at(
        self,
        idx: int | torch.Tensor,
        *others_idx: int | slice | torch.Tensor,
        copy: bool | None = None,
        per_row: bool = False,
    ) -> torch.Tensor:
        """
        Get the value of the tensor at the given index.

        Parameters
        ----------
        idx : int | torch.Tensor
            Index of the element to get from most recent to least recent (that has not been discarded yet).
            Passing a 1D tensor for advanced (aka fancy) indexing is supported, but this is requiring allocating fresh
            memory instead of returning a view, which is less efficient.
        others_idx : int | slice | torch.Tensor, optional
            Index of the elements to extract from the selected tensor. In case of advanced indexing, this is equivalent
            but significantly more efficient than doing this extraction in a latter stage.
        copy: bool | None, optional
            If `None`, then memory will be allocated only if necessary. If `True`, then memory will be allocated
            systematically instead of returning a view. If `False`, then allocating memory is forbidden and will raise
            an exception if returning a view is impossible.
        per_row : bool, optional
            If True, `idx` is an integer tensor shaped as one slot, `self.buffer.shape[1:]`, selecting a ring slot per
            element; `others_idx` is unused. The result is that slot-shaped gather, in fresh memory.
        """
        # The slot arithmetic runs on Python integers: the host index only ever selects a slot, and a tensor operand
        # would put the selection itself on the tensor path
        rel_idx = (int(self.idx) - idx) % self.N
        if per_row:
            return self.buffer.gather(0, rel_idx[None])[0]

        assert len(others_idx) < self.buffer.ndim
        tensor = self.buffer[(rel_idx, *others_idx)]
        if tensor.untyped_storage().data_ptr() == self.buffer.untyped_storage().data_ptr():
            if copy:
                tensor = tensor.clone()
        elif copy == False:
            gs.raise_exception("Allocating memory is necessary but 'copy=False'.")
        return tensor

    def set(self, tensor: torch.Tensor):
        """
        Set the current position of the ring buffer.

        Parameters
        ----------
        tensor : torch.Tensor
            The tensor to copy into the ring buffer.
        """
        self.buffer[int(self.idx)] = tensor

    def rotate(self):
        """Advance the index to the next slot, wrapping around the ring."""
        self.idx.add_(1).remainder_(self.N)
