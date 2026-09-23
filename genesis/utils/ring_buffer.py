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
            If True, `idx` must be a 1D tensor of length self.buffer.shape[1] selecting one ring slot per row of
            the second buffer dimension. `others_idx` applies to the remaining dimensions. Result shape:
            (self.buffer.shape[1], *trailing_slice_shape). Always allocates memory.
        """
        # 'idx' is free to be a device tensor: a 0-dim host tensor is a valid scalar operand of a device tensor, so the
        # result follows the device of 'idx' and the selection below stays where the buffer lives
        rel_idx = (self.idx - idx) % self.N
        if per_row:
            sub = self.buffer[(slice(None), slice(None), *others_idx)] if others_idx else self.buffer
            idx_expanded = rel_idx.view(1, -1, *([1] * (sub.ndim - 2))).expand(1, *sub.shape[1:])
            return sub.gather(0, idx_expanded).squeeze(0)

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
        self.buffer[self.idx] = tensor

    def rotate(self):
        """Advance the index to the next slot, wrapping around the ring."""
        self.idx[()] = (self.idx + 1) % self.N
