import torch

# from dflash_demo.selectot_demo import top_k

torch.set_printoptions(threshold=float('inf'))


def _dspark_sparse_width(swa_window: int, block_size: int) -> int:
    """128-aligned width of the DSpark sparse-index rows."""
    return -(-(swa_window + block_size) // 128) * 128


block_size = 5  # DSpark 生成的草稿长度
swa_window = 8  # 滑动窗口注意力长度
seq_lens = torch.tensor([10, 3, 0])
# seq_lens = torch.Tensor([1000])
seq_lens = seq_lens.to(torch.int32)
print("seq_lens")
print(seq_lens)
bs = int(seq_lens.shape[0])
device = seq_lens.device
# width = _dspark_sparse_width(swa_window, block_size) # 128
width = 18
context_lens = seq_lens.clamp(max=swa_window) # 有效的历史窗口长度
print("context_lens")
print(context_lens)

positions = torch.full((bs, width), -1, dtype=torch.int32, device=device) # 计算历史 SWA 窗口的位置
# print("positions is :")
# print(positions)
window_col = torch.arange(swa_window, dtype=torch.int32, device=device)
print("window_col")
print(window_col)
print("seq_lens - context_lens")
print(seq_lens - context_lens)
window_pos = (seq_lens - context_lens).unsqueeze(1) + window_col
print("window_pos")
print(window_pos)
window_valid = window_col.unsqueeze(0) < context_lens.unsqueeze(1)
print("window_valid")
print(window_valid)
positions[:, :swa_window] = torch.where(window_valid, window_pos, -1)  # 将整个 Draft Block 追加到历史窗口后面
print("positions")
print(positions)
block_off = torch.arange(block_size, dtype=torch.int32, device=device)
print("block_off")
print(block_off)
block_row = torch.arange(bs, device=device).unsqueeze(1)
print("block_row")
print(block_row)
print(" context_lens.unsqueeze(1) + block_off (index)")
print(context_lens.unsqueeze(1) + block_off)
print("seq_lens.unsqueeze(1) + block_off (value)")
print(seq_lens.unsqueeze(1) + block_off)
positions[block_row, context_lens.unsqueeze(1) + block_off] = (
        seq_lens.unsqueeze(1) + block_off
)
print("positions")
print(positions)

indices = (
    positions.view(bs, 1, width)
    .expand(bs, block_size, width)
    .reshape(bs * block_size, width)
)   # 将每个 Request 的索引扩展到每个 Query
print("indices")
print(indices)
print(indices.shape)

ori_sparse_indices = indices
print(ori_sparse_indices.unsqueeze(1).contiguous())

print("seq_lens.repeat_interleave(block_size)")
print(seq_lens.repeat_interleave(block_size))
row_valid = seq_lens.repeat_interleave(block_size) > 0
print("row_valid")
print(row_valid)
print("context_lens + block_size")
print(context_lens + block_size)
lengths = (context_lens + block_size).repeat_interleave(block_size)
print("lengths")
print(lengths)
print("torch.where(row_valid, lengths, 0)")
print(torch.where(row_valid, lengths, 0))  # 计算每一个 Query 的有效长度