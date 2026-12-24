import torch

# from dflash_demo.selectot_demo import top_k

torch.set_printoptions(threshold=float('inf'))


def _dspark_sparse_width(swa_window: int, block_size: int) -> int:
    """128-aligned width of the DSpark sparse-index rows."""
    return -(-(swa_window + block_size) // 128) * 128


block_size = 5
swa_window = 8
seq_lens = torch.tensor([10, 3, 0])
# seq_lens = torch.tensor([10, 30, 110])
seq_lens = seq_lens.to(torch.int32)
bs = int(seq_lens.shape[0])
device = seq_lens.device

width = block_size + swa_window
# width = _dspark_sparse_width(swa_window, block_size)
print(width)
context_lens = seq_lens.clamp(max=swa_window)

positions = torch.full((bs, width), -1, dtype=torch.int32, device=device)
window_col = torch.arange(swa_window, dtype=torch.int32, device=device)
window_pos = (seq_lens - context_lens).unsqueeze(1) + window_col
window_valid = window_col.unsqueeze(0) < context_lens.unsqueeze(1)
positions[:, :swa_window] = torch.where(window_valid, window_pos, -1)

block_off = torch.arange(block_size, dtype=torch.int32, device=device)
block_row = torch.arange(bs, device=device).unsqueeze(1)
positions[block_row, context_lens.unsqueeze(1) + block_off] = (
        seq_lens.unsqueeze(1) + block_off
)

indices = (
    positions.view(bs, 1, width)
    .expand(bs, block_size, width)
    .reshape(bs * block_size, width)
)
row_valid = seq_lens.repeat_interleave(block_size) > 0
lengths = (context_lens + block_size).repeat_interleave(block_size)

src = indices
print(src)
src_len = torch.where(row_valid, lengths, 0)
src = src.unsqueeze(1)
"""
src.shape = [15, 1, 13]
dst.shape = [20, 1, 13]
"""
dst = torch.zeros(20, 1, 13)
dst.fill_(-1)
dst[: src.shape[0]].copy_(src)
if src.shape[0] < dst.shape[0]:
    dst[src.shape[0]:, :, 0] = 0
# print(dst)
# topk_dst = torch.zeros()
# topk_dst.zero_()
# topk_dst[: src_len.shape[0], 0].copy_(src_len)
